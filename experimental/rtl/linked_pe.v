`timescale 1ns/1ps
// One head of one column. All columns advance in lockstep, including empty
// slots during fill/drain. The left boundary holds metadata through done.
// The LSB lane carries the lowest element index in each beat.
module linked_pe #(parameter W=4, BUFFERED=1, A=$clog2(128/W), ISOLATE=0, GATED=0, SRAM=0) (
    input wire clk, reset, start_valid, qk_valid, uv_valid, u_ready, done_ready,
    output wire start_ready, qk_ready, uv_ready, u_valid, done_valid,
    input wire [16*W-1:0] k, v, q_in,
    input wire [32*W-1:0] u_in,
    input wire live_in, first_in,
    input wire [15:0] remaining_in,
    input wire [31:0] m_in, l_in,
    output wire [A-1:0] k_addr, v_addr,
    output wire [16*W-1:0] q_out,
    output wire [32*W-1:0] u_out,
    output wire live_out,
    output wire [15:0] remaining_out,
    output wire [31:0] m_out, l_out
);
    reg [A-1:0] rq, ru, wu;
    wire take_q=qk_ready && qk_valid, take_uv=uv_ready && uv_valid;
    wire send_u=u_valid && u_ready, commit=done_valid && done_ready;
    wire [31:0] old_m,old_l,new_m,new_l;
    wire [15:0] remaining;
    wire [32*W-1:0] old_u,new_u;
    assign k_addr=rq;
    assign v_addr=ru;
    // The same beat addresses wrap once per slot. The read of an old Q
    // precedes the incoming write on that edge. Incoming U trails its read.
    always @(posedge clk) begin
        if(reset) begin rq<=0; ru<=0; wu<=0; end
        else begin
            if(take_q) rq<=rq+1'b1;
            if(take_uv) ru<=ru+1'b1;
            if(send_u) wu<=wu+1'b1;
        end
    end
    generate if(BUFFERED) begin : buf_slot
        reg [16*W-1:0] queries [0:128/W-1];
        reg [32*W-1:0] states [0:128/W-1];
        reg [31:0] m,l;
        reg [15:0] count;
        reg live;
        if(SRAM) begin : macro_slot
            payload_sram #(.W(W)) store(
                .clk(clk),.reset(reset),.start(start_ready && start_valid),
                .take_q(take_q),.take_uv(take_uv),.send_u(send_u),
                .rq(rq),.ru(ru),.wu(wu),.q_in(q_in),.u_in(u_in),
                .old_q(q_out),.old_u(old_u)
            );
        end else if(GATED) begin : word_clocks
            // Low-transparent enables model integrated clock gates. Physical
            // implementation requires library ICG cells and clock-tree checks.
            genvar j;
            for(j=0;j<128/W;j=j+1) begin : word
                wire q_clock,u_clock;
                payload_clock q_gate(clk,!reset && take_q && rq==j,q_clock);
                payload_clock u_gate(clk,!reset && send_u && wu==j,u_clock);
                always @(posedge q_clock) queries[j]<=q_in;
                always @(posedge u_clock) states[j]<=u_in;
            end
        end else begin : full_clocks
            always @(posedge clk) begin
                if(take_q) queries[rq]<=q_in;
                if(send_u) states[wu]<=u_in;
            end
        end
        always @(posedge clk) begin
            if(reset) live<=0;
            else if(commit) begin
                live<=live_in;
                m<=m_in; l<=l_in; count<=remaining_in;
            end
        end
        if(!SRAM) begin : register_reads
            assign q_out=queries[rq];
            assign old_u=states[ru];
        end
        assign live_out=live;
        assign remaining=count;
        assign old_m=m;
        assign old_l=l;
    end else begin : row_input
        assign q_out=q_in;
        assign old_u=u_in;
        assign live_out=live_in;
        assign remaining=remaining_in;
        assign old_m=m_in;
        assign old_l=l_in;
    end endgenerate

    // A causal suffix or a partial last tile can leave masked columns. They
    // keep the same beat timing and forward the prior state unchanged. At
    // most two prior U groups await output in the overlapped datapath.
    reg [32*W-1:0] bypass [0:1];
    wire masked=remaining==0;
    always @(posedge clk) if(take_uv && masked) bypass[ru[0]]<=old_u;
    assign remaining_out=masked ? 0 : remaining-1'b1;
    assign u_out=masked ? bypass[wu[0]] : new_u;
    assign m_out=masked ? old_m : new_m;
    assign l_out=masked ? old_l : new_l;

    // Optional operand isolation affects only the discarded compute result.
    // All live payload, including masked suffixes, still traverses the links.
    wire quiet = ISOLATE && (!live_out || masked);
    attention_pe #(.LANES(W),.DOT_LANES(W),.OVERLAP(1)) compute (
        .clk(clk),.reset(reset),.start_valid(start_valid),.start_ready(start_ready),
        .first(BUFFERED ? 1'b0 : first_in),.m_in(quiet ? 32'd0 : old_m),.l_in(quiet ? 32'd0 : old_l),
        .qk_valid(qk_valid),.qk_ready(qk_ready),.q(quiet ? {16*W{1'b0}} : q_out),
        .k(quiet ? {16*W{1'b0}} : k),
        .uv_valid(uv_valid),.uv_ready(uv_ready),.u_in(quiet ? {32*W{1'b0}} : old_u),
        .v(quiet ? {16*W{1'b0}} : v),
        .u_valid(u_valid),.u_ready(u_ready),.u_out(new_u),
        .done_valid(done_valid),.done_ready(done_ready),.m_out(new_m),.l_out(new_l),.score()
    );
endmodule

module payload_clock(input wire clk, enable, output wire pulse);
    reg latched;
    always @* if(!clk) latched<=enable;
    assign pulse=clk && latched;
endmodule

// A single read address per vector is shared by parallel heads. Load each
// column's 4096 bits once before scanning the active query suffix.
module stationary_kv #(parameter W=4, A=$clog2(128/W)) (
    input wire clk, load,
    input wire [A-1:0] addr, k_addr, v_addr,
    input wire [16*W-1:0] k_in, v_in,
    output wire [16*W-1:0] k, v
);
    reg [16*W-1:0] keys [0:128/W-1], values [0:128/W-1];
    always @(posedge clk) if(load) begin keys[addr]<=k_in; values[addr]<=v_in; end
    assign k=keys[k_addr];
    assign v=values[v_addr];
endmodule
