`timescale 1ns/1ps
// One of the stationary K or V arrays. Each line holds F consecutive FP16
// elements. Banks are ganged for width and selected in groups for depth.
module cached_store #(parameter F=64, N=16, AW=$clog2(N*(128/F))) (
    input wire clk,write,read,
    input wire [AW-1:0] address,
    input wire [16*F-1:0] din,
    output wire [16*F-1:0] dout
);
    localparam GROUPS=(N*(128/F)+31)/32, GW=GROUPS>1 ? $clog2(GROUPS) : 1;
    wire [GW-1:0] select_group=address >> 5;
    wire [4:0] addr=address;
    reg [GW-1:0] group_q;
    always @(posedge clk) if(read) group_q<=select_group;
    wire [16*F-1:0] result [0:GROUPS-1];
    genvar g,i;
    generate for(g=0;g<GROUPS;g=g+1) begin : depth
        for(i=0;i<F/4;i=i+1) begin : stripe
            fakeram45_32x64 mem(
                .clk(clk),.ce_in((write || read) && select_group==g),
                .we_in(write),.addr_in(addr),.wd_in(din[64*i+:64]),
                .w_mask_in(~64'd0),.rd_out(result[g][64*i+:64])
            );
        end
    end endgenerate
    assign dout=GROUPS==1 ? result[0] : result[group_q];
`ifdef SRAM_CHECK
    always @(posedge clk) begin
        if(read && write) $fatal(1,"KV 1RW collision");
        if((read || write) && address>=N*(128/F)) $fatal(1,"KV address overflow");
    end
`endif
endmodule

// One line of staging per broadcast. Load only the selected bank group.
// Each new line's lowest W elements go straight into the broadcast register.
module cached_stream #(parameter W=4,F=64) (
    input wire clk, step, begin_line,
    input wire [16*F-1:0] line,
    output reg [16*W-1:0] word
);
    generate if(F==W) begin : equal
        always @(posedge clk) if(step) word<=line;
    end else begin : wide
        reg [16*(F-W)-1:0] tail;
        always @(posedge clk) if(step) begin
            word<=begin_line ? line[16*W-1:0] : tail[16*W-1:0];
            tail<=begin_line ? line[16*F-1:16*W] : tail>>(16*W);
        end
    end endgenerate
endmodule

// Shared cache and broadcast controller. K advances every dot-product cycle.
// V advances on alternate cycles. Reading K[0] during the previous done
// handshake hides all but the very first prime of each tile.
module cached_broadcast #(parameter W=4,N=16,F=64,AW=$clog2(N*(128/F))) (
    input wire clk,reset,kv_write,
    input wire [AW-1:0] kv_addr,
    input wire [16*F-1:0] k_in,v_in,
    input wire prime,launch,take_q,take_uv,
    input wire [15:0] key_index,
    output wire [16*W-1:0] k,v
);
    localparam LINES=128/F, R=F/W, A=$clog2(128/W);
    reg [A-1:0] rq,ru;
    reg step_v;
    wire [A-1:0] k_beat=launch ? 0 : rq+1'b1;
    wire [A-1:0] k_ahead=k_beat+1'b1;
    wire [A-1:0] v_ahead=ru+1'b1;
    wire step_k=launch || (take_q && !(&rq));
    wire first_v=take_q && (&rq);
    wire next_v=take_uv && !(&ru);
    wire read_k=prime || (step_k && !(&k_beat) && k_ahead%R==0);
    wire read_v=first_v || (next_v && v_ahead%R==0);
    wire [AW-1:0] k_addr=key_index*LINES+(prime ? 0 : k_ahead/R);
    wire [AW-1:0] v_addr=key_index*LINES+(first_v ? 0 : v_ahead/R);
    wire [16*F-1:0] k_line,v_line;
    always @(posedge clk) begin
        if(reset) begin rq<=0; ru<=0; step_v<=0; end
        else begin
            if(take_q) rq<=rq+1'b1;
            if(take_uv) ru<=ru+1'b1;
            step_v<=first_v || next_v;
        end
    end
    cached_store #(.F(F),.N(N)) keys(
        .clk(clk),.write(kv_write),.read(!reset && read_k),
        .address(kv_write ? kv_addr : k_addr),.din(k_in),.dout(k_line));
    cached_store #(.F(F),.N(N)) values(
        .clk(clk),.write(kv_write),.read(!reset && read_v),
        .address(kv_write ? kv_addr : v_addr),.din(v_in),.dout(v_line));
    cached_stream #(.W(W),.F(F)) key_stream(
        .clk(clk),.step(step_k),.begin_line(k_beat%R==0),.line(k_line),.word(k));
    cached_stream #(.W(W),.F(F)) value_stream(
        .clk(clk),.step(step_v),.begin_line(ru%R==0),.line(v_line),.word(v));
`ifdef SRAM_CHECK
    integer k_reads=0,v_reads=0;
    always @(posedge clk) if(!reset) begin
        if(prime) begin k_reads=0; v_reads=0; end
        if(read_k) k_reads=k_reads+1;
        if(read_v) v_reads=v_reads+1;
        if(take_q && ^k===1'bx) $fatal(1,"undefined broadcast K");
        if(take_uv && ^v===1'bx) $fatal(1,"undefined broadcast V");
        if(take_uv && (&ru) && (k_reads!=LINES || v_reads!=LINES))
            $fatal(1,"cache access count");
    end
`endif
endmodule
