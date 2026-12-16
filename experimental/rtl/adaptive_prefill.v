`timescale 1ns/1ps
// Host supplies geometry, calibrated cutoff and two triples of cost estimates.
// The performance counter is sampled after the shared first KV load. That
// tile is already resident when the first command is accepted downstream.
module adaptive_prefill (
    input wire clk, reset, job_valid,
    output wire job_ready,
    input wire [31:0] tokens, cols, slots, cached_slots, observed, threshold,
    input wire [63:0] slow_spill, slow_group, slow_hybrid,
    input wire [63:0] fast_spill, fast_group, fast_hybrid,
    output wire cmd_valid, cmd_last,
    input wire cmd_ready,
    output wire [31:0] cmd_lo, cmd_hi, cmd_start, cmd_stop, cmd_local,
    output reg [1:0] cmd_policy
);
    localparam IDLE=0, GROUP=1, HYBRID=2, RESULT=3, RUN=4;
    reg [2:0] state;
    reg [31:0] n, width, normal_slots, pin_slots;
    reg [63:0] group_cost, hybrid_cost;
    wire slow = observed > threshold;
    wire ready, result_valid, available, accept;
    wire [1:0] winner;
    wire [63:0] unused_cost;
    assign job_ready = !reset && state==IDLE && ready;
    adaptive_select selector (
        .clk(clk), .reset(reset), .in_ready(ready),
        .in_valid((state==IDLE && job_valid) || state==GROUP || state==HYBRID),
        .in_id(state[1:0]), .in_last(state==HYBRID),
        .in_cycles(state==GROUP ? group_cost : state==HYBRID ? hybrid_cost :
                   slow ? slow_spill : fast_spill),
        .result_valid(result_valid), .result_ready(accept),
        .result_id(winner), .result_cycles(unused_cost), .result_available(available)
    );
    wire [31:0] chosen_slots = winner==2 ? pin_slots : normal_slots;
    wire legal = available && n!=0 && width!=0 &&
                 (winner==0 || chosen_slots!=0 || width>=n);
    prefill_sequencer commands (
        .clk(clk), .reset(reset), .job_valid(result_valid && legal), .job_ready(accept),
        .tokens(n), .cols(width), .selected_id(winner), .slots(chosen_slots),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready), .cmd_last(cmd_last),
        .cmd_lo(cmd_lo), .cmd_hi(cmd_hi), .cmd_start(cmd_start),
        .cmd_stop(cmd_stop), .cmd_local(cmd_local)
    );
    always @(posedge clk) begin
        if (reset) state <= IDLE;
        else case (state)
            IDLE: if (job_valid && job_ready) begin
                n<=tokens; width<=cols; normal_slots<=slots; pin_slots<=cached_slots;
                group_cost<=slow ? slow_group : fast_group;
                hybrid_cost<=slow ? slow_hybrid : fast_hybrid;
                state<=GROUP;
            end
            GROUP: if (ready) state<=HYBRID;
            HYBRID: if (ready) state<=RESULT;
            RESULT: if (result_valid && accept) begin
                cmd_policy<=winner;
                state<=legal ? RUN : IDLE;
            end
            RUN: if (cmd_valid && cmd_ready && cmd_last) state<=IDLE;
            default: state<=IDLE;
        endcase
    end
endmodule
