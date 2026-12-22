// A single (head, stationary key) intersection. Only the arithmetic
// functions below use simulator binary64. No synthesis/PPA claims for them.
`timescale 1ns/1ps
module kv64_cell #(
    parameter D=128, L=4, C=16, COL=0, HEAD=0, UPPER=7,
    parameter HOP=1, DEPTH=2+((C-1)*(UPPER-HOP))/((D+L-1)/L)
)(
    input wire clk,reset,step,
    input wire load, input wire [15:0] word_idx,
    input wire [63:0] k_in,v_in,
    output reg load_down, output reg [15:0] word_down,
    output reg [63:0] k_down,v_down,
    input wire [L-1:0] q_en,
    input wire [L*16-1:0] q_tag,q_word,
    input wire [L*64-1:0] q_in,
    output reg [L-1:0] q_en_r,
    output reg [L*16-1:0] q_tag_r,q_word_r,
    output reg [L*64-1:0] q_r,
    input wire [15:0] base,
    input wire causal,
    input wire left_valid,
    input wire [15:0] left_tag,
    input wire [64*(D+2)-1:0] left_state,
    output wire right_valid, output reg [15:0] right_tag,
    output reg [64*(D+2)-1:0] right_state,
    output wire [15:0] restore_tag
);
    localparam S=64*(D+2);
    reg [63:0] keys[0:D-1],values[0:D-1];
    reg [63:0] acc[0:L-1];
    reg [63:0] scores[0:DEPTH-1];
    reg [15:0] tags[0:DEPTH-1];
    reg [DEPTH-1:0] full;
    reg [15:0] delay;
    reg dot_valid;
    reg [15:0] dot_tag;
    reg [63:0] dot_score;
    assign restore_tag=dot_tag;
    assign right_valid=(delay==1);
    wire fire=(COL==0) ? dot_valid : left_valid;
    wire [15:0] tag=(COL==0) ? dot_tag : left_tag;
    wire [63:0] score=(COL==0 || HOP==UPPER) ? dot_score : scores[tag%DEPTH];
    wire masked=causal && tag < base+COL;
    wire first=(COL==0 && base==0);

    // Keep multiply and add separate, including the serial dot. Rounding
    // occurs at each FP64 operation. No implicit scale or FMA.
    function automatic [63:0] mac(input [63:0] a,b,c);
        real product;
        begin
            product=$bitstoreal(a)*$bitstoreal(b);
            mac=$realtobits(product+$bitstoreal(c));
        end
    endfunction
    `include "kv64_exp.svh"
    function automatic [S-1:0] update(input [S-1:0] state,input [63:0] ds,input init);
        integer i;
        real m,score_r,peak,alpha,beta,numerator,scaled,term;
        begin
            score_r=$bitstoreal(ds);
            m=init ? score_r : $bitstoreal(state[0+:64]);
            peak=(m>=score_r)?m:score_r;
            alpha=init ? 0.0 : $bitstoreal(negative_exp($realtobits(m-peak)));
            beta=$bitstoreal(negative_exp($realtobits(score_r-peak)));
            update[0+:64]=$realtobits(peak);
            scaled=init ? 0.0 : $bitstoreal(state[64+:64])*alpha;
            update[64+:64]=$realtobits(scaled+beta);
            for(i=0;i<D;i=i+1) begin
                numerator=init ? 0.0 : $bitstoreal(state[(i+2)*64+:64]);
                scaled=numerator*alpha;
                term=$bitstoreal(values[i])*beta;
                update[(i+2)*64+:64]=$realtobits(scaled+term);
            end
        end
    endfunction

    integer j;
    reg [63:0] sum;
    always @(posedge clk) begin
        if(reset) begin
            load_down<=0; q_en_r<=0; delay<=0; dot_valid<=0; full<=0;
        end else if(step) begin
            load_down<=load;
            if(load) begin
                word_down<=word_idx; k_down<=k_in; v_down<=v_in;
                keys[word_idx]<=k_in;
                values[word_idx]<=v_in;
            end
            q_en_r<=q_en;
            dot_valid<=0;
            for(j=0;j<L;j=j+1) if(q_en[j]) begin
                q_tag_r[j*16+:16]<=q_tag[j*16+:16];
                q_word_r[j*16+:16]<=q_word[j*16+:16];
                q_r[j*64+:64]<=q_in[j*64+:64];
                sum=mac(q_in[j*64+:64],keys[q_word[j*16+:16]],
                        q_word[j*16+:16]==0 ? 64'b0 : acc[j]);
                acc[j]<=sum;
                if(q_word[j*16+:16]==D-1) begin
                    dot_valid<=1;
                    dot_tag<=q_tag[j*16+:16];
                    dot_score<=sum;
                end
            end
            // The score goes only to the PE directly above this MAC.
            // A tagged queue compensates for the faster lower wavefront.
            if(COL!=0 && HOP!=UPPER && dot_valid) begin
                scores[dot_tag%DEPTH]<=dot_score;
                tags[dot_tag%DEPTH]<=dot_tag;
                full[dot_tag%DEPTH]<=1;
            end
            if(delay!=0) delay<=delay-1;
            if(fire) begin
                if(COL!=0 && HOP!=UPPER) full[tag%DEPTH]<=0;
                right_tag<=tag;
                right_state<=masked ? left_state : update(left_state,score,first);
                delay<=UPPER;
            end
`ifndef SYNTHESIS
            if(COL!=0 && dot_valid && full[dot_tag%DEPTH])
                $fatal(1,"score overflow h%0d c%0d q%0d",HEAD,COL,dot_tag);
            if(COL!=0 && HOP==UPPER && (dot_valid!==left_valid || (fire && dot_tag!==tag)))
                $fatal(1,"score/state phase mismatch h%0d c%0d q%0d",HEAD,COL,tag);
            if(fire && COL!=0 && HOP!=UPPER && (!full[tag%DEPTH] || tags[tag%DEPTH]!==tag))
                $fatal(1,"state without matching score h%0d c%0d q%0d",HEAD,COL,tag);
            if(fire && delay>1) $fatal(1,"upper PE overrun");
            if(load && (|q_en || dot_valid || delay!=0 || |full)) $fatal(1,"KV overwritten while live");
`endif
        end
    end
endmodule
