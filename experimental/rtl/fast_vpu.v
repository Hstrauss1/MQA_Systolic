`timescale 1ns/1ps
// Upper online-softmax unit for a pre-scaled FP32 score. B=128/LANES.
// If start is accepted at edge t, the next start is allowed at t+B.
// M,L and the first UV input transfer at t+9. UV inputs and U outputs
// occupy B consecutive edges each. Output i transfers at input i + 3.
// No downstream backpressure. The caller reserves these windows.
module fast_vpu #(parameter LANES=4) (
    input wire clk,reset,start_valid,first,
    input wire [31:0] score,m_in,l_in,
    input wire [32*LANES-1:0] u_in,
    input wire [16*LANES-1:0] v,
    output wire start_ready,uv_ready,u_valid,
    output wire [32*LANES-1:0] u_out,
    output wire meta_valid,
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



    localparam BEATS=128/LANES;
    localparam ONE=32'h3f800000;
    localparam COUNT=$clog2(BEATS+1);
    reg [COUNT-1:0] cooldown,remaining;
    reg [8:0] scalar;
    reg [2:0] vector_pipe;
    assign start_ready=!reset && cooldown==0;
    wire accept=start_valid && start_ready;
    assign meta_valid=!reset && scalar[8];
    assign uv_ready=!reset && remaining!=0;
    assign u_valid=!reset && vector_pipe[2];

    // Each scalar input is consumed before or on the next permissible
    // start, even at B=8. The final register copies the preceding context
    // on the same edge as the next start changes high, empty and replace.
    wire [31:0] old_key=m_in[31] ? ~m_in : m_in ^ 32'h80000000;
    wire [31:0] score_key=score[31] ? ~score : score ^ 32'h80000000;
    wire rise=first || score_key>old_key;
    reg [31:0] high,low,prior_l,delta;
    reg replace_max,empty;
    wire [31:0] difference,factor;
    fp32_add subtract(low,high ^ 32'h80000000,difference);
    fp32_exp_pipe exponential(clk,delta,factor);

    wire [31:0] alpha=empty ? 0 : replace_max ? factor : ONE;
    wire [31:0] scaled_l,next_l;
    reg [31:0] product_l,beta,scale;
    fp32_mul denom_mul(prior_l,alpha,scaled_l);
    fp32_add denom_add(product_l,beta,next_l);

    reg vec_empty,vec_replace;
    reg [31:0] vec_scale,mul_scale;
    always @(posedge clk) begin
        if(reset) begin
            scalar<=0; vector_pipe<=0; cooldown<=0; remaining<=0;
        end else begin
            scalar<={scalar[7:0],accept};
            vector_pipe<={vector_pipe[1:0],uv_ready};
            if(accept) begin
                cooldown<=BEATS-1;
                high<=rise ? score : m_in;
                low<=rise ? m_in : score;
                prior_l<=first ? 0 : l_in;
                replace_max<=rise;
                empty<=first;
            end else if(cooldown!=0) cooldown<=cooldown-1'b1;
            if(scalar[0]) delta<=empty ? 0 : difference;
            // Five exp clocks t+2..t+6, then a multiply and an add.
            if(scalar[6]) begin
                product_l<=scaled_l;
                beta<=replace_max ? ONE : factor;
                scale<=empty ? 0 : factor;
            end
            if(scalar[7]) begin
                m_out<=high; l_out<=next_l;
                vec_empty<=empty; vec_replace<=replace_max;
                vec_scale<=scale;
                remaining<=BEATS;
            end else if(uv_ready) remaining<=remaining-1'b1;
            if(uv_ready) mul_scale<=vec_scale;
        end
    end

    // For a new maximum beta is exactly one. Otherwise alpha is one.
    // Select the scaled term, round that product, then add the unit term.
    // The adder has the same signed-zero and DAZ rules as multiplication
    // by +1 for finite data. There is no fused contraction.
    genvar j;
    generate
        if(LANES!=4 && LANES!=8 && LANES!=16) begin : invalid
            unsupported_fast_vpu_width bad();
        end
        for(j=0;j<LANES;j=j+1) begin : lane
            wire [31:0] old=vec_empty ? 0 : u_in[32*j+:32];
            wire [31:0] value=widen(v[16*j+:16]);
            reg [31:0] operand,unit,rounded,unit_delay,result;
            wire [31:0] product,sum;
            fp32_mul mult(operand,mul_scale,product);
            fp32_add add(rounded,unit_delay,sum);
            always @(posedge clk) begin
                if(uv_ready) begin
                    operand<=vec_replace ? old : value;
                    unit<=vec_replace ? value : old;
                end
                if(vector_pipe[0]) begin rounded<=product; unit_delay<=unit; end
                if(vector_pipe[1]) result<=sum;
            end
            assign u_out[32*j+:32]=result;
        end
    endgenerate
endmodule
