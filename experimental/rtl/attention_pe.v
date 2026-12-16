`timescale 1ns/1ps
// One head, one key per transaction, d=128. Finite FP16 Q/K/V streams.
// The caller stores (max, denominator, numerator[0:127]) between keys.
// A new row requires first=1. Only the final consumer divides u by l.
// LANES divides 128. DOT_LANES is 1 or LANES. Lane 0 is least significant.
module attention_pe #(parameter PIPE_EXP=1, LANES=1, DOT_LANES=1, OVERLAP=0) (
    input wire clk, reset,
    input wire start_valid, output wire start_ready, input wire first,
    input wire [31:0] m_in, l_in,
    input wire qk_valid, output wire qk_ready, input wire [16*DOT_LANES-1:0] q, k,
    input wire uv_valid, output wire uv_ready,
    input wire [32*LANES-1:0] u_in, input wire [16*LANES-1:0] v,
    output reg u_valid, input wire u_ready, output wire [32*LANES-1:0] u_out,
    output wire done_valid, input wire done_ready,
    output reg [31:0] m_out, l_out, score
);
    function [31:0] widen;
        input [15:0] h;
        reg [10:0] f;
        reg [7:0] e;
        integer j;
        begin
            e = {3'b0,h[14:10]} + 8'd112;
            f = {1'b0,h[9:0]};
            if (h[14:10]==0) begin
                e = 113;
                for (j=0;j<10;j=j+1)
                    if (!f[10]) begin f=f<<1; e=e-1; end
                if (h[9:0]==0) e=0;
            end else if (&h[14:10]) e=255;
            widen={h[15],e,f[9:0],13'b0};
        end
    endfunction

    localparam IDLE=0, DOT=1, FLUSH=2, SCALE=3, COMPARE=4, DIFF=5,
               EXP_WAIT=6, NORM_MUL=7, NORM_ADD=8, U_MUL=9, V_MUL=10,
               SUM=11, DONE=12, REDUCE=13;
    localparam ONE=32'h3f800000;
    reg [3:0] stage;
    reg [6:0] index;
    reg [2:0] wait_left;
    reg empty, new_max, dot_valid;
    reg [31:0] acc, product, smaller, delta, alpha, beta, left, value;
    reg [31:0] result0;
    assign u_out[31:0]=result0;
    wire [32*LANES-1:0] partial;
    assign partial[31:0]=acc;
    wire [31:0] old_key = m_out[31] ? ~m_out : (m_out ^ 32'h80000000);
    wire [31:0] score_key = score[31] ? ~score : (score ^ 32'h80000000);
    wire replace_max = empty || score_key > old_key;
    reg [31:0] ma, mb, aa, ab;
    wire [31:0] mul, add, factor;
    fp32_mul multiplier(ma,mb,mul);
    fp32_add adder(aa,ab,add);
    generate
        if (PIPE_EXP) begin : pipeline
            fp32_exp_pipe exp_unit(clk,delta,factor);
        end else begin : direct
            fp32_exp_neg exp_unit(delta,factor);
        end
    endgenerate
    always @* begin
        ma=widen(q[15:0]); mb=widen(k[15:0]);
        aa=acc; ab=product;
        case (stage)
            SCALE: begin ma=acc; mb=32'h3db504f3; end // 1/sqrt(128)
            DIFF: begin aa=smaller; ab=m_out ^ 32'h80000000; end
            NORM_MUL: begin ma=alpha; mb=l_out; end
            NORM_ADD: begin aa=product; ab=beta; end
            U_MUL: begin ma=alpha; mb=empty ? 32'd0 : u_in[31:0]; end
            V_MUL: begin ma=beta; mb=value; end
            SUM: begin
                aa=left; ab=product;
                if (OVERLAP) begin ma=alpha; mb=empty ? 32'd0 : u_in[31:0]; end
            end
            REDUCE: if (DOT_LANES>1) ab=partial[index*32+:32];
        endcase
    end
    assign start_ready = !reset && stage==IDLE;
    assign qk_ready = !reset && stage==DOT;
    wire next_uv = OVERLAP && stage==SUM && index!=128/LANES-1;
    assign uv_ready = !reset && (stage==U_MUL || next_uv) && (!u_valid || u_ready);
    assign done_valid = !reset && stage==DONE && !u_valid;

    // Additional value lanes optionally share the serial dot-product work.
    // All lanes use a common pair of scale factors and one valid/ready beat.
    genvar lane;
    generate for(lane=1;lane<LANES;lane=lane+1) begin : lanes
        wire [31:0] qi,ki,prod,sum;
        reg [31:0] accum, right, lhs, val, result;
        if (lane<DOT_LANES) begin : dual
            assign qi=widen(q[lane*16+:16]);
            assign ki=widen(k[lane*16+:16]);
        end else begin : vector_only
            assign qi=0;
            assign ki=0;
        end
        wire [31:0] old = empty ? 0 : u_in[lane*32+:32];
        wire u_product = stage==U_MUL || (OVERLAP && stage==SUM);
        wire vec = u_product || stage==V_MUL;
        wire [31:0] x = u_product ? alpha : beta;
        wire [31:0] y = u_product ? old : val;
        fp32_mul mult((DOT_LANES==1 || vec) ? x : qi,
                      (DOT_LANES==1 || vec) ? y : ki,prod);
        fp32_add plus((DOT_LANES==1 || stage==SUM) ? lhs : accum,right,sum);
        assign partial[lane*32+:32]=accum;
        assign u_out[lane*32+:32]=result;
        always @(posedge clk) begin
            if (stage==IDLE && start_valid) accum<=0;
            if (stage==DOT && dot_valid || stage==FLUSH) accum<=sum;
            if ((lane<DOT_LANES && stage==DOT && qk_valid) || stage==V_MUL)
                right<=prod;
            if (uv_ready && uv_valid) begin
                lhs<=prod;
                val<=widen(v[lane*16+:16]);
            end
            if (stage==SUM) result<=sum;
        end
    end endgenerate
    always @(posedge clk) begin
        if (reset) begin
            stage<=IDLE; u_valid<=0; dot_valid<=0;
        end else begin
            if (u_valid && u_ready) u_valid<=0;
            case (stage)
                IDLE: if (start_valid) begin
                    empty<=first; m_out<=first ? 0 : m_in;
                    l_out<=first ? 0 : l_in;
                    acc<=0; index<=0; dot_valid<=0; stage<=DOT;
                end
                DOT: begin
                    if (dot_valid) acc<=add;
                    dot_valid<=qk_valid;
                    if (qk_valid) begin
                        product<=mul; index<=index+1;
                        if (index==128/DOT_LANES-1) stage<=FLUSH;
                    end
                end
                FLUSH: begin
                    acc<=add; dot_valid<=0; index<=DOT_LANES>1 ? 1 : 0;
                    stage<=DOT_LANES>1 ? REDUCE : SCALE;
                end
                REDUCE: begin
                    acc<=add; index<=index+1;
                    if(index==DOT_LANES-1) begin index<=0; stage<=SCALE; end
                end
                SCALE: begin score<=mul; stage<=COMPARE; end
                COMPARE: begin
                    new_max<=replace_max;
                    smaller<=replace_max ? m_out : score;
                    if (replace_max) m_out<=score;
                    stage<=DIFF;
                end
                DIFF: begin
                    delta<=empty ? 0 : add;
                    wait_left<=PIPE_EXP ? 5 : 0;
                    stage<=EXP_WAIT;
                end
                EXP_WAIT: if (wait_left!=0) wait_left<=wait_left-1;
                          else begin
                              alpha<=empty ? 0 : (new_max ? factor : ONE);
                              beta<=new_max ? ONE : factor;
                              stage<=NORM_MUL;
                          end
                NORM_MUL: begin product<=mul; stage<=NORM_ADD; end
                NORM_ADD: begin l_out<=add; stage<=U_MUL; end
                U_MUL: if (uv_ready && uv_valid) begin
                    left<=mul; value<=widen(v[15:0]); stage<=V_MUL;
                end
                // The prior output can remain stalled while the next left
                // product is resident. Never overwrite it with another sum.
                V_MUL: if (!OVERLAP || !u_valid || u_ready) begin
                    product<=mul; stage<=SUM;
                end
                SUM: begin
                    u_valid<=1; result0<=add; index<=index+1;
                    if (uv_ready && uv_valid) begin
                        left<=mul; value<=widen(v[15:0]); stage<=V_MUL;
                    end else stage<=index==128/LANES-1 ? DONE : U_MUL;
                end
                DONE: if (done_valid && done_ready) stage<=IDLE;
                default: stage<=IDLE;
            endcase
        end
    end
endmodule
