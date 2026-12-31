`timescale 1ns/1ps
// Four-lane upper PE for the scaled KV array and its tiled comparator.
// The scalar and vector datapaths are local to this PE. As in fast_vpu,
// one coefficient is exactly +1. Round the other product before addition.
// A masked (identity) key bypasses all arithmetic, including signed zeros.
//
// An accepted start at edge t reserves these rising edges, with no stalls:
// t+9                m_out,l_out valid for the next column
// t+9+DELAY .. +40+DELAY    32 U,V input beats
// t+12+DELAY .. +43+DELAY   32 U output beats, out_m,out_l held with U
// The next start can occur at t+32. For two columns, DELAY=6 on the
// left aligns its U directly with the right input when launched at t+9.
module kvfast_vpu #(parameter DELAY=0) (
    input wire clk,reset,start_valid,first,identity,
    input wire [31:0] score,m_in,l_in,
    input wire [127:0] u_in, input wire [63:0] v,
    output wire start_ready,meta_valid,
    output reg [31:0] m_out,l_out,
    output wire uv_ready,u_valid,output wire [127:0] u_out,
    output reg [31:0] out_m,out_l
);
    function [31:0] widen;
        input [15:0] h;
        reg [10:0] f;
        reg [7:0] e;
        integer j;
        begin
            e={3'b0,h[14:10]}+8'd112;
            f={1'b0,h[9:0]};
            if(h[14:10]==0) begin
                e=113;
                for(j=0;j<10;j=j+1)
                    if(!f[10]) begin f=f<<1; e=e-1; end
                if(h[9:0]==0) e=0;
            end else if(&h[14:10]) e=255;
            widen={h[15],e,f[9:0],13'b0};
        end
    endfunction

    localparam ONE=32'h3f800000;
    reg [8+DELAY:0] phase;
    reg [4:0] cooldown,word_idx;
    reg [2:0] pipe;
    reg [1:0] packet,masked;
    assign start_ready=!reset && cooldown==0;
    wire accept=start_valid && start_ready;
    wire begin_vec=phase[8+DELAY];
    assign meta_valid=!reset && phase[8];
    assign uv_ready=!reset && (begin_vec || word_idx!=0);
    assign u_valid=!reset && pipe[2];

    // Use the same FP32 adder for the score difference and denominator.
    // Their t+1 and t+8 slots cannot collide at a minimum spacing of 32.
    wire [31:0] old_key=m_in[31] ? ~m_in : m_in^32'h80000000;
    wire [31:0] new_key=score[31] ? ~score : score^32'h80000000;
    wire rise=!identity && (first || new_key>old_key);
    reg replace_max,empty,skip;
    reg [31:0] high,low,prior_l,delta,product_l,beta,scale;
    wire [31:0] scalar_sum,factor,scaled_l;
    fp32_add scalar_add(phase[0] ? low : product_l,
                        phase[0] ? high^32'h80000000 : beta,scalar_sum);
    fp32_exp_pipe exponential(clk,delta,factor);
    fp32_mul denom_mul(prior_l,factor,scaled_l);

    // At vector start, latch this query's flags and factor independently
    // of the next scalar launch. The product uses vec_scale one edge later.
    reg vec_replace,vec_empty,vec_skip;
    reg [31:0] vec_scale;
    wire up=begin_vec ? replace_max : vec_replace;
    wire clear=begin_vec ? empty : vec_empty;
    wire bypass=begin_vec ? skip : vec_skip;
    always @(posedge clk) begin
        if(reset) begin
            phase<=0; cooldown<=0; word_idx<=0;
            pipe<=0; packet<=0; masked<=0;
        end else begin
            phase<={phase[7+DELAY:0],accept};
            pipe<={pipe[1:0],uv_ready};
            packet<={packet[0],begin_vec};
            masked<={masked[0],uv_ready && bypass};
            if(accept) begin
                cooldown<=31;
                high<=rise ? score : m_in;
                low<=(identity || first) ? 0 : (rise ? m_in : score);
                prior_l<=(first && !identity) ? 0 : l_in;
                replace_max<=rise; empty<=first && !identity; skip<=identity;
            end else if(cooldown!=0) cooldown<=cooldown-1'b1;
            if(phase[0]) delta<=empty || skip ? 0 : scalar_sum;
            if(phase[6]) begin
                product_l<=replace_max ? scaled_l : prior_l;
                beta<=replace_max ? ONE : factor;
                scale<=empty || skip ? 0 : factor;
            end
            if(phase[7]) begin
                m_out<=high;
                l_out<=skip ? prior_l : scalar_sum;
            end
            if(begin_vec) begin
                vec_replace<=replace_max; vec_empty<=empty; vec_skip<=skip;
                vec_scale<=scale;
            end
            if(uv_ready) word_idx<=word_idx+1'b1;
            if(packet[1]) begin out_m<=m_out; out_l<=l_out; end
        end
    end

    genvar j;
    generate
        if(DELAY!=0 && DELAY!=6) begin : invalid
            unsupported_kvfast_delay bad();
        end
        for(j=0;j<4;j=j+1) begin : lane
            wire [31:0] old=clear ? 0 : u_in[32*j+:32];
            wire [31:0] value=bypass ? 0 : widen(v[16*j+:16]);
            reg [31:0] operand,unit,rounded,unit_delay,result;
            wire [31:0] product,sum;
            fp32_mul mult(operand,vec_scale,product);
            fp32_add add(rounded,unit_delay,sum);
            always @(posedge clk) begin
                if(uv_ready) begin
                    operand<=up ? old : value;
                    unit<=up ? value : old;
                end
                if(pipe[0]) begin rounded<=product; unit_delay<=unit; end
                if(pipe[1]) result<=masked[1] ? unit_delay : sum;
            end
            assign u_out[32*j+:32]=result;
        end
    endgenerate
endmodule
