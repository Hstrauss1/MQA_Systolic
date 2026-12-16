`timescale 1ns/1ps
// Stationary V storage. The even and odd absolute token IDs use
// disjoint banks. Each token has 32 fill words, then 128/W read beats.
module wave_values #(parameter N=8,W=4) (
    input wire clk,reset,wr,
    input wire [15:0] token,
    input wire [4:0] word_index,
    input wire [63:0] v_in,
    input wire read0,read1,
    input wire [15:0] token0,token1,
    input wire [4:0] beat0,beat1,
    output wire [16*W-1:0] v0,v1
);
    localparam STRIPES=W/4, BEATS=128/W, GROUPS=N/(2*STRIPES);
    localparam SEL=GROUPS==1 ? 1 : $clog2(GROUPS);
    wire [15:0] wa=(token>>1)*BEATS+word_index/STRIPES;
    wire [15:0] ra[0:1];
    wire [1:0] rd={read1,read0};
    assign ra[0]=(token0>>1)*BEATS+beat0;
    assign ra[1]=(token1>>1)*BEATS+beat1;
    wire [16*W-1:0] value[0:1];
    assign v0=value[0];
    assign v1=value[1];
    genvar p,g,s;
    generate
        if((N!=8 && N!=16 && N!=32) || (W!=4 && W!=8 && W!=16)) begin : invalid
            bad_wave_values_geometry bad();
        end
        for(p=0;p<2;p=p+1) begin : column
            wire [16*W-1:0] data[0:GROUPS-1];
            reg [SEL-1:0] selected;
            wire [15:0] row=ra[p];
            always @(posedge clk) if(rd[p]) selected<=row>>5;
            assign value[p]=GROUPS==1 ? data[0] : data[selected];
            for(g=0;g<GROUPS;g=g+1) begin : group
                wire re=rd[p] && (row>>5)==g;
                wire we=wr && token[0]==p && (wa>>5)==g;
                for(s=0;s<STRIPES;s=s+1) begin : stripe
                    wire put=we && word_index%STRIPES==s;
                    fakeram45_32x64 mem(
                        .clk(clk),.ce_in(!reset && (put || re)),.we_in(put),
                        .addr_in(put ? wa[4:0] : row[4:0]),
                        .wd_in(v_in),.w_mask_in(~64'd0),.rd_out(data[g][s*64+:64]));
                end
            end
        end
    endgenerate
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset) begin
        if(wr && (read0 || read1 || token>=N)) $fatal(1,"invalid V fill");
        if(read0 && (token0[0] || token0>=N || beat0>=BEATS)) $fatal(1,"bad even V read");
        if(read1 && (!token1[0] || token1>=N || beat1>=BEATS)) $fatal(1,"bad odd V read");
    end
`endif
endmodule

// N FP32 vectors. Read and write may coincide only on opposite beat
// parities. Within a parity, consecutive queries occupy consecutive
// rows. Stripe 0 holds the two lowest FP32 lanes.
module wave_carry #(parameter N=8,W=4) (
    input wire clk,reset,rd,
    input wire [15:0] rq,
    input wire [4:0] rb,
    input wire wr,
    input wire [15:0] wq,
    input wire [4:0] wb,
    input wire [32*W-1:0] din,
    output wire [32*W-1:0] dout
);
    localparam STRIPES=W/2, BEATS=128/W, GROUPS=N*BEATS/64;
    localparam SEL=GROUPS==1 ? 1 : $clog2(GROUPS);
    wire [15:0] ra=rq*(BEATS/2)+(rb>>1);
    wire [15:0] wa=wq*(BEATS/2)+(wb>>1);
    wire [32*W-1:0] data[0:2*GROUPS-1];
    reg [SEL:0] selected;
    // Low selector bit is the read parity. Keep the selector registered
    // beside the synchronous SRAM outputs, including across group changes.
    always @(posedge clk) if(rd) selected<={ra[SEL+4:5],rb[0]};
    assign dout=data[selected];
    genvar p,g,s;
    generate
        if((N!=8 && N!=16 && N!=32) || (W!=4 && W!=8 && W!=16)) begin : invalid
            bad_wave_carry_geometry bad();
        end
        for(p=0;p<2;p=p+1) begin : parity
            for(g=0;g<GROUPS;g=g+1) begin : group
                wire re=rd && rb[0]==p && (ra>>5)==g;
                wire we=wr && wb[0]==p && (wa>>5)==g;
                for(s=0;s<STRIPES;s=s+1) begin : stripe
                    fakeram45_32x64 mem(
                        .clk(clk),.ce_in(!reset && (re || we)),.we_in(we),
                        .addr_in(we ? wa[4:0] : ra[4:0]),
                        .wd_in(din[s*64+:64]),.w_mask_in(~64'd0),.rd_out(data[2*g+p][s*64+:64]));
                end
            end
        end
    endgenerate
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset) begin
        if(rd && wr && rb[0]==wb[0]) $fatal(1,"carry parity conflict");
        if(rd && (rq>=N || rb>=BEATS)) $fatal(1,"bad carry read");
        if(wr && (wq>=N || wb>=BEATS)) $fatal(1,"bad carry write");
    end
`endif
endmodule
