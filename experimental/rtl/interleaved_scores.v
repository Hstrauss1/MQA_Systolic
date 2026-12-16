`timescale 1ns/1ps
// L independent serial score meshes. The caller starts successive queries
// on successive lanes 128/L clocks apart. Lane zero occupies the low bits.
// The per-cell merge is combinational, so it adds no registered cycle.
module interleaved_scores #(parameter H=2,C=2,L=2) (
    input wire clk,reset,
    input wire [L-1:0] in_valid,
    input wire [16*L-1:0] q_index,key_base,
    input wire [16*H*L-1:0] q_in,
    input wire [16*C*L-1:0] k_in,
    output wire [H*C-1:0] score_valid,
    output wire [32*H*C-1:0] score,
    output wire [16*H*C-1:0] score_q,score_k
);
    localparam N=H*C;
    wire [N-1:0] lane_valid [0:L-1];
    wire [32*N-1:0] lane_score [0:L-1];
    wire [16*N-1:0] lane_query [0:L-1],lane_key [0:L-1];
    genvar l,j,b;
    generate
        if (L<1 || L>128 || (128%L)!=0 || H<1 || C<1) begin : invalid
            invalid_interleaved_scores_configuration bad();
        end
        for (l=0;l<L;l=l+1) begin : lanes
            systolic_scores #(.H(H),.C(C)) mesh (
                .clk(clk),.reset(reset),.in_valid(in_valid[l]),
                .q_index(q_index[l*16+:16]),.key_base(key_base[l*16+:16]),
                .q_in(q_in[l*16*H+:16*H]),.k_in(k_in[l*16*C+:16*C]),
                .score_valid(lane_valid[l]),.score(lane_score[l]),
                .score_q(lane_query[l]),.score_k(lane_key[l]));
        end
        for (j=0;j<N;j=j+1) begin : combine
            wire [L-1:0] valid;
            wire [63:0] payload [0:L-1];
            wire [63:0] result;
            for (l=0;l<L;l=l+1) begin : source
                assign valid[l] = lane_valid[l][j];
                assign payload[l] = {lane_query[l][16*j+:16],lane_key[l][16*j+:16],
                                     lane_score[l][32*j+:32]};
            end
            // One reduction tree per output bit. Different cells may use
            // different lanes on the very same clock.
            for (b=0;b<64;b=b+1) begin : bit_mux
                wire [L-1:0] data;
                for (l=0;l<L;l=l+1) begin : select_bit
                    assign data[l]=payload[l][b];
                end
                assign result[b] = |(data & valid);
            end
            assign score_valid[j] = |valid;
            assign score_q[16*j+:16] = result[63:48];
            assign score_k[16*j+:16] = result[47:32];
            assign score[32*j+:32] = result[31:0];
`ifndef SYNTHESIS
            always @(posedge clk) begin
                if (!reset && ((valid & (valid-1'b1)) != 0))
                    $fatal(1,"interleaved_scores collision at cell %0d",j);
            end
`endif
        end
    endgenerate
endmodule
