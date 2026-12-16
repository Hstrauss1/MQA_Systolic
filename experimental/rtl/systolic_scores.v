`timescale 1ns/1ps
// Serial d=128 lower mesh. A valid beat supplies every west and north
// edge, without input skew. A bubble advances through the same registers.
// All 128 accepted beats of a query share the tags on its first beat.
// Output index = head*C+column. Mask by key tag in the upper consumer.
module systolic_scores #(parameter H=2, C=2) (
    input wire clk,reset,in_valid,
    input wire [15:0] q_index,key_base,
    input wire [16*H-1:0] q_in,
    input wire [16*C-1:0] k_in,
    output wire [H*C-1:0] score_valid,
    output wire [32*H*C-1:0] score,
    output wire [16*H*C-1:0] score_q,score_k
);
    reg [6:0] beat;
    reg [15:0] query_hold,base_hold;
    wire first = beat==0;
    wire last = &beat;
    wire [15:0] query_tag = first ? q_index : query_hold;
    wire [15:0] base_tag = first ? key_base : base_hold;
    always @(posedge clk) begin
        if (reset) begin
            beat <= 0;
            query_hold <= 0;
            base_hold <= 0;
        end else if (in_valid) begin
            beat <= beat + 1'b1;
            if (first) begin
                query_hold <= q_index;
                base_hold <= key_base;
            end
        end
    end

    wire [34:0] west [0:H-1];
    wire [32:0] north [0:C-1];
    wire [34:0] right [0:H*C-1];
    wire [32:0] down [0:H*C-1];
    genvar h,c;
    generate
        for (c=0;c<C;c=c+1) begin : columns
            wire [15:0] key_tag = base_tag + c;
            score_boundary_delay #(.WIDTH(33),.DELAY(c)) align_key (
                .clk(clk),.reset(reset),.din({in_valid,key_tag,k_in[16*c+:16]}),
                .dout(north[c]));
        end
        for (h=0;h<H;h=h+1) begin : rows
            score_boundary_delay #(.WIDTH(35),.DELAY(h)) align_query (
                .clk(clk),.reset(reset),.din({in_valid,first,last,query_tag,q_in[16*h+:16]}),
                .dout(west[h]));
            for (c=0;c<C;c=c+1) begin : column
                localparam J = h*C+c;
                wire [34:0] q;
                wire [32:0] k;
                if (c==0) assign q = west[h];
                else assign q = right[J-1];
                if (h==0) assign k = north[c];
                else assign k = down[J-C];
                score_mesh_mac mac (
                    .clk(clk),.reset(reset),.q(q),.k(k),.q_next(right[J]),.k_next(down[J]),
                    .score_valid(score_valid[J]),.score(score[32*J+:32]),
                    .score_q(score_q[16*J+:16]),.score_k(score_k[16*J+:16]));
            end
        end
    endgenerate
endmodule

module score_boundary_delay #(parameter WIDTH=35, DELAY=0) (
    input wire clk,reset,
    input wire [WIDTH-1:0] din,
    output wire [WIDTH-1:0] dout
);
    wire [WIDTH-1:0] path [0:DELAY];
    assign path[0] = din;
    genvar i;
    generate for (i=0;i<DELAY;i=i+1) begin : stage
        reg [WIDTH-1:0] data;
        always @(posedge clk) data <= reset ? 0 : path[i];
        assign path[i+1] = data;
    end endgenerate
    assign dout = path[DELAY];
endmodule

module score_mesh_mac (
    input wire clk,reset,
    input wire [34:0] q,
    input wire [32:0] k,
    output reg [34:0] q_next,
    output reg [32:0] k_next,
    output reg score_valid,
    output reg [31:0] score,
    output reg [15:0] score_q,score_k
);
    // Exact binary16 to binary32 widening, including half subnormals.
    function [31:0] widen;
        input [15:0] x;
        reg [10:0] fraction;
        reg [7:0] exponent;
        integer i;
        begin
            exponent = {3'b000,x[14:10]} + 8'd112;
            fraction = {1'b0,x[9:0]};
            if (x[14:10]==0) begin
                exponent = 8'd113;
                for (i=0;i<10;i=i+1) begin
                    if (!fraction[10]) begin
                        fraction = fraction << 1;
                        exponent = exponent - 1'b1;
                    end
                end
                if (x[9:0]==0) exponent = 0;
            end else if (&x[14:10]) exponent = 8'hff;
            widen = {x[15],exponent,fraction[9:0],13'b0};
        end
    endfunction

    reg prod_valid,prod_first,prod_last,sum_last;
    reg [31:0] product,acc;
    reg [15:0] pending_q,pending_k;
    wire [31:0] multiplied,added,scaled;
    fp32_mul dot_mul(widen(q[15:0]),widen(k[15:0]),multiplied);
    fp32_add dot_add(prod_first ? 32'b0 : acc,product,added);
    fp32_mul scale_mul(acc,32'h3db504f3,scaled);
    always @(posedge clk) begin
        if (reset) begin
            q_next <= 0;
            k_next <= 0;
            prod_valid <= 0;
            sum_last <= 0;
            score_valid <= 0;
        end else begin
            // Only registered neighbor data is consumed to the east/south.
            q_next <= q;
            k_next <= k;
            prod_valid <= q[34] && k[32];
            if (q[34] && k[32]) begin
                product <= multiplied;
                prod_first <= q[33];
                prod_last <= q[32];
            end
            sum_last <= prod_valid && prod_last;
            if (prod_valid) begin
                acc <= added;
                if (prod_last) begin
                    pending_q <= q_next[31:16];
                    pending_k <= k_next[31:16];
                end
            end
            score_valid <= sum_last;
            if (sum_last) begin
                score <= scaled;
                score_q <= pending_q;
                score_k <= pending_k;
            end
        end
    end
endmodule
