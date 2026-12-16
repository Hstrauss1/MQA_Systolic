`timescale 1ns/1ps
// Same arithmetic and storage as cached_pe. The caller can pause UV after
// the dot product while old state drains. Stall before issuing any U write.
module cluster_fused_pe #(parameter W=4, A=$clog2(128/W)) (
    input wire clk,reset,q_write,launch,active,first,extract,allow_uv,
    input wire [A-1:0] q_addr,
    input wire [16*W-1:0] q_in,k,v,
    input wire [4:0] extract_word,
    output wire start_ready,qk_ready,uv_ready,done_valid,
    output reg [31:0] m,l,
    output wire [127:0] u
);
    localparam BANKS=(W==4 ? 3 : 4);
    reg [A-1:0] rq,ru,wu;
    reg prime_u,return_u,emit_half;
    reg [32*W-1:0] prior;
    wire [32*W-1:0] next_u,u_data;
    wire [16*W-1:0] q_data;
    wire [31:0] next_m,next_l;
    wire write_valid,raw_uv;
    assign uv_ready=raw_uv && allow_uv;

    // Q0 is prefetched at launch. U0 is prefetched after the dot product.
    // Later U reads and result writes occupy alternating clocks. A register
    // between the synchronous read and multiplier holds the previous U beat.
    wire q_read=active && (launch || (qk_ready && !(&rq)));
    wire [A-1:0] next_q_addr=launch ? 0 : rq+1'b1;
    wire u_read=active && !first && (prime_u || (uv_ready && !(&ru)));
    wire [A-1:0] next_u_addr=prime_u ? 0 : ru+1'b1;
    wire u_write=active && write_valid;
    always @(posedge clk) begin
        if(reset) begin
            rq<=0; ru<=0; wu<=0;
            prime_u<=0; return_u<=0;
        end else begin
            if(qk_ready) rq<=rq+1'b1;
            if(uv_ready) ru<=ru+1'b1;
            if(write_valid) wu<=wu+1'b1;
            prime_u<=qk_ready && (&rq);
            return_u<=u_read;
            if(return_u) prior<=u_data;
            if(done_valid && active) begin m<=next_m; l<=next_l; end
            if(extract) emit_half<=extract_word[0];
        end
    end

    // W4 has a dedicated Q bank and two U banks. W8 places the query in
    // the upper 16 words of the first two banks. U uses all four low halves.
    wire [63:0] rd [0:BANKS-1];
    genvar b;
    generate
        if(W!=4 && W!=8) begin : bad_width
            unsupported_cached_width invalid();
        end
        if(W==4) begin : narrow
            assign q_data=rd[2];
            assign u_data={rd[1],rd[0]};
            assign u=u_data;
        end else begin : wide
            assign q_data={rd[1],rd[0]};
            assign u_data={rd[3],rd[2],rd[1],rd[0]};
            assign u=emit_half ? u_data[255:128] : u_data[127:0];
        end
        for(b=0;b<BANKS;b=b+1) begin : state_bank
            localparam HAS_Q=(W==4 ? b==2 : b<2);
            localparam HAS_U=(W==4 ? b<2 : 1);
            localparam QLANE=(W==4 ? 0 : b%2);
            localparam ULANE=(W==4 ? b%2 : b);
            wire qr=HAS_Q && q_read;
            wire qw=HAS_Q && q_write;
            wire ur=HAS_U && u_read;
            wire uw=HAS_U && u_write;
            wire ex=HAS_U && extract && (W==4 || extract_word[0]==b/2);
            wire [4:0] qa=(W==4 ? 0 : 16)+(qw ? q_addr : next_q_addr);
            wire [4:0] ua=ex ? extract_word/(W/4) : (uw ? wu : next_u_addr);
            wire [63:0] wd=qw ? q_in[64*QLANE+:64] : next_u[64*ULANE+:64];
            fakeram45_32x64 mem(
                .clk(clk),.ce_in(!reset && (qr || qw || ur || uw || ex)),.we_in(qw || uw),
                .addr_in(qr || qw ? qa : ua),.wd_in(wd),.w_mask_in(~64'd0),.rd_out(rd[b])
            );
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset && (0+qr+qw+ur+uw+ex)>1)
                $fatal(1,"cached state 1RW collision");
`endif
        end
    endgenerate

    attention_pe #(.LANES(W),.DOT_LANES(W),.OVERLAP(1),.PIPE_EXP(1)) arithmetic(
        .clk(clk),.reset(reset),.start_valid(launch),.start_ready(start_ready),
        .first(first),.m_in(m),.l_in(l),.qk_valid(1'b1),.qk_ready(qk_ready),
        .q(q_data),.k(k),.uv_valid(allow_uv),.uv_ready(raw_uv),
        .u_in(prior),.v(v),.u_valid(write_valid),.u_ready(1'b1),.u_out(next_u),
        .done_valid(done_valid),.done_ready(1'b1),.m_out(next_m),.l_out(next_l),.score()
    );
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset) begin
        if(launch && (!start_ready || rq!=0 || ru!=0 || wu!=0)) $fatal(1,"cached phase mismatch");
        if(active && qk_ready && ^q_data===1'bx) $fatal(1,"unavailable Q");
        if(active && !first && uv_ready && (return_u || ^prior===1'bx)) $fatal(1,"unavailable U");
        if(active && write_valid && ^next_u===1'bx) $fatal(1,"invalid U write");
    end
`endif
endmodule
