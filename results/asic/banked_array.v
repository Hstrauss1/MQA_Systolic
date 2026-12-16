`timescale 1ns/1ps
// Lockstep multi-head pipeline. One advance starts a slot in all columns.
// External source supplies a Q stream followed by a U stream, while holding
// slot metadata stable. An empty slot (inject=0) flushes one column.
module banked_array #(parameter W=4, H=2, C=3, A=$clog2(128/W), ISOLATE=0, GATED=0, SRAM=0) (
    input wire clk, reset, start_valid, qk_valid, uv_valid, u_ready, done_ready,
    output wire start_ready, qk_ready, uv_ready, u_valid, done_valid, mismatch,
    input wire [C-1:0] load,
    input wire [A-1:0] load_addr,
    input wire [16*W-1:0] k_in, v_in,
    input wire inject, first,
    input wire [15:0] remaining,
    input wire [16*W*H-1:0] q_in,
    input wire [32*W*H-1:0] u_in,
    input wire [32*H-1:0] m_in,l_in,
    output wire [32*W*H-1:0] u_out,
    output wire [32*H-1:0] m_out,l_out,
    output wire live,
    output wire [15:0] left
);
    wire [A-1:0] ka,va;
    wire [A-1:0] local_k [0:C-1], local_v [0:C-1];
    wire [4:0] flags [0:H*C-1];
    wire [H*C-1:0] diverged;
    assign {start_ready,qk_ready,uv_ready,u_valid,done_valid}=flags[0];
    assign mismatch=|diverged;
    wire [16*W-1:0] keys [0:C-1], values [0:C-1];
    genvar c,h;
    generate for(c=0;c<C;c=c+1) begin : column
        stationary_kv_sram #(.W(W)) store(
            .reset(reset),.start(start_valid && start_ready),
            .take_k(qk_valid && qk_ready),.take_v(uv_valid && uv_ready),
            .clk(clk),.load(load[c]),.addr(load_addr),.k_addr(local_k[c]),.v_addr(local_v[c]),
            .k_in(k_in),.v_in(v_in),.k(keys[c]),.v(values[c])
        );
    end
    for(h=0;h<H;h=h+1) begin : row
        wire [16*W-1:0] qs [0:C];
        wire [32*W-1:0] us [0:C];
        wire [31:0] ms [0:C], ls [0:C];
        wire [15:0] rem [0:C];
        wire occupied [0:C];
        assign qs[0]=q_in[h*16*W+:16*W];
        assign us[0]=u_in[h*32*W+:32*W];
        assign ms[0]=m_in[h*32+:32];
        assign ls[0]=l_in[h*32+:32];
        assign rem[0]=remaining;
        assign occupied[0]=inject;
        assign u_out[h*32*W+:32*W]=us[C];
        assign m_out[h*32+:32]=ms[C];
        assign l_out[h*32+:32]=ls[C];
        if(h==0) begin
            assign live=occupied[C];
            assign left=rem[C];
        end
        for(c=0;c<C;c=c+1) begin : cell_block
            localparam J=h*C+c;
            wire [A-1:0] k_index,v_index;
            if(h==0) begin assign local_k[c]=k_index; assign local_v[c]=v_index; end
            if(J==0) begin assign ka=k_index; assign va=v_index; end
            assign diverged[J]=(flags[J]!=flags[0]) || k_index!=ka || v_index!=va ||
                                occupied[C]!=live;
            linked_pe #(.W(W),.BUFFERED(c!=0),.ISOLATE(ISOLATE),.GATED(GATED),.SRAM(SRAM)) lane_group (
                .clk(clk),.reset(reset),.start_valid(start_valid),.qk_valid(qk_valid),
                .uv_valid(uv_valid),.u_ready(u_ready),.done_ready(done_ready),
                .start_ready(flags[J][4]),.qk_ready(flags[J][3]),.uv_ready(flags[J][2]),
                .u_valid(flags[J][1]),.done_valid(flags[J][0]),.k(keys[c]),.v(values[c]),
                .q_in(qs[c]),.u_in(us[c]),.live_in(occupied[c]),.first_in(first),
                .remaining_in(rem[c]),.m_in(ms[c]),.l_in(ls[c]),.k_addr(k_index),
                .v_addr(v_index),.q_out(qs[c+1]),.u_out(us[c+1]),.live_out(occupied[c+1]),
                .remaining_out(rem[c+1]),.m_out(ms[c+1]),.l_out(ls[c+1])
            );
        end
    end endgenerate
endmodule
