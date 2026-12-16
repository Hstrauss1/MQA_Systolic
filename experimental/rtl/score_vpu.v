`timescale 1ns/1ps
// Upper online-softmax/vector unit. One already-scaled, finite FP32
// score per transaction. No Q/K ports or implicit scaling. The scalar
// handshake samples first, score and prior M,L. Each accepted vector
// beat carries LANES FP32 numerators and the matching finite FP16 V.
// Lane 0 is least significant. The caller normalizes after the final key.
module score_vpu #(parameter LANES=4) (
    input wire clk,reset,
    input wire start_valid, output wire start_ready,
    input wire first,
    input wire [31:0] score,m_in,l_in,
    input wire uv_valid, output wire uv_ready,
    input wire [32*LANES-1:0] u_in, input wire [16*LANES-1:0] v,
    output reg u_valid, input wire u_ready, output wire [32*LANES-1:0] u_out,
    output wire done_valid, input wire done_ready,
    output reg [31:0] m_out,l_out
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


    localparam IDLE=0,COMPARE=1,DIFF=2,EXP_WAIT=3,NORM_MUL=4,
               NORM_ADD=5,U_MUL=6,V_MUL=7,SUM=8,DONE=9;
    localparam ONE=32'h3f800000;
    localparam BEATS=128/LANES;
    reg [3:0] stage;
    reg [6:0] index;
    reg [2:0] wait_left;
    reg empty,new_max;
    reg [31:0] sample,smaller,delta,alpha,beta;
    wire [31:0] old_key=m_out[31] ? ~m_out : m_out ^ 32'h80000000;
    wire [31:0] score_key=sample[31] ? ~sample : sample ^ 32'h80000000;
    wire replace_max=empty || score_key>old_key;
    wire [31:0] factor,scalar_add;
    fp32_exp_pipe exp_unit(clk,delta,factor);
    assign start_ready=!reset && stage==IDLE;
    assign done_valid=!reset && stage==DONE && !u_valid;
    assign uv_ready=!reset && (stage==U_MUL || (stage==SUM && index!=BEATS-1))
                    && (!u_valid || u_ready);
    wire take=uv_valid && uv_ready;
    wire free_result=!u_valid || u_ready;

    // One multiplier and adder per lane. Lane 0 also computes the
    // max difference and denominator before any U,V beats are taken.
    genvar j;
    generate
        if(LANES<1 || LANES>128 || 128%LANES!=0) begin : invalid
            invalid_score_vpu_width bad();
        end
        for(j=0;j<LANES;j=j+1) begin : lane
            reg [31:0] lhs,rhs,val,result;
            wire [31:0] old=empty ? 0 : u_in[32*j+:32];
            wire [31:0] x=stage==V_MUL ? beta : alpha;
            wire [31:0] y=stage==V_MUL ? val : (j==0 && stage==NORM_MUL) ? l_out : old;
            wire [31:0] a=(j==0 && stage==DIFF) ? smaller :
                          (j==0 && stage==NORM_ADD) ? rhs : lhs;
            wire [31:0] b=(j==0 && stage==DIFF) ? m_out ^ 32'h80000000 :
                          (j==0 && stage==NORM_ADD) ? beta : rhs;
            wire [31:0] product,sum;
            fp32_mul mult(x,y,product);
            fp32_add plus(a,b,sum);
            if(j==0) assign scalar_add=sum;
            assign u_out[32*j+:32]=result;
            always @(posedge clk) begin
                if(take) begin lhs<=product; val<=widen(v[16*j+:16]); end
                if((stage==V_MUL && free_result) || (j==0 && stage==NORM_MUL))
                    rhs<=product;
                if(stage==SUM) result<=sum;
            end
        end
    endgenerate

    always @(posedge clk) begin
        if(reset) begin stage<=IDLE; u_valid<=0; end
        else begin
            if(u_valid && u_ready) u_valid<=0;
            case(stage)
                IDLE: if(start_valid) begin
                    empty<=first; sample<=score; index<=0;
                    m_out<=first ? 0 : m_in;
                    l_out<=first ? 0 : l_in;
                    stage<=COMPARE;
                end
                COMPARE: begin
                    new_max<=replace_max;
                    smaller<=replace_max ? m_out : sample;
                    if(replace_max) m_out<=sample;
                    stage<=DIFF;
                end
                DIFF: begin delta<=empty ? 0 : scalar_add; wait_left<=5; stage<=EXP_WAIT; end
                EXP_WAIT: if(wait_left!=0) wait_left<=wait_left-1'b1;
                          else begin
                              alpha<=empty ? 0 : (new_max ? factor : ONE);
                              beta<=new_max ? ONE : factor;
                              stage<=NORM_MUL;
                          end
                NORM_MUL: stage<=NORM_ADD;
                NORM_ADD: begin l_out<=scalar_add; stage<=U_MUL; end
                U_MUL: if(take) stage<=V_MUL;
                V_MUL: if(free_result) stage<=SUM;
                SUM: begin
                    u_valid<=1; index<=index+1'b1;
                    if(index==BEATS-1) stage<=DONE;
                    else stage<=take ? V_MUL : U_MUL;
                end
                DONE: if(done_ready && done_valid) stage<=IDLE;
                default: stage<=IDLE;
            endcase
        end
    end
endmodule
