`timescale 1ns/1ps
// One job is the winning policy from adaptive_select plus host geometry.
// slots = aligned carry bytes / (heads * (520 + (selected_id==2 ? 256 : 0))).
// Spill uses slots only to locate the on-chip suffix. Group and hybrid use
// slots to limit each query group. Invalid jobs produce no commands.
module prefill_sequencer (
    input  wire        clk,
    input  wire        reset,
    input  wire        job_valid,
    output wire        job_ready,
    input  wire [31:0] tokens,
    input  wire [31:0] cols,
    input  wire [1:0]  selected_id,
    input  wire [31:0] slots,
    output wire        cmd_valid,
    input  wire        cmd_ready,
    output reg  [31:0] cmd_lo,
    output reg  [31:0] cmd_hi,
    output reg  [31:0] cmd_start,
    output reg  [31:0] cmd_stop,
    output reg  [31:0] cmd_local,
    output wire        cmd_last
);
    // Half-open query and KV ranges. A group's final KV interval may
    // extend beyond cmd_hi. Only tokens (not cmd_hi) clips its right edge.
    reg [31:0] total, width, capacity;
    reg active;
    wire group_end = cmd_stop >= cmd_hi;
    assign cmd_valid = active && !reset;
    assign cmd_last = cmd_valid && group_end && cmd_hi == total;
    assign job_ready = !reset && (!active || (cmd_last && cmd_ready));

    // All counters are 32-bit unsigned. Include carry-out before clipping.
    function [31:0] add_clip;
        input [31:0] a, b, limit;
        reg [32:0] sum;
        begin
            sum = {1'b0, a} + {1'b0, b};
            add_clip = sum > {1'b0, limit} ? limit : sum[31:0];
        end
    endfunction

    wire [31:0] first_stop = cols < tokens ? cols : tokens;
    wire [31:0] suffix = slots >= tokens ? 32'd0 : tokens - slots;
    wire spill = selected_id == 0;
    wire feasible = tokens != 0 && cols != 0 && selected_id != 3 &&
                    (spill || slots != 0 || first_stop == tokens);
    always @(posedge clk) begin
        if (reset) begin
            active <= 0;
        end else if (job_valid && job_ready) begin
            active <= feasible;
            total <= tokens;
            width <= first_stop;
            capacity <= slots;
            cmd_lo <= 0;
            cmd_hi <= spill ? tokens : add_clip(first_stop, slots, tokens);
            cmd_start <= 0;
            cmd_stop <= first_stop;
            // Queries ending on tile zero do not occupy a slot.
            cmd_local <= spill && suffix > first_stop ? suffix : first_stop;
        end else if (cmd_valid && cmd_ready) begin
            if (cmd_last) begin
                active <= 0;
            end else if (group_end) begin
                // Every subsequent group fits in SRAM. Restart KV at zero.
                cmd_lo <= cmd_hi;
                cmd_hi <= add_clip(cmd_hi, capacity, total);
                cmd_start <= 0;
                cmd_stop <= width;
                cmd_local <= cmd_hi;
            end else begin
                // The local boundary stays fixed while finished queries exit.
                if (cmd_lo < cmd_stop) cmd_lo <= cmd_stop;
                cmd_start <= cmd_stop;
                cmd_stop <= add_clip(cmd_stop, width, total);
            end
        end
    end
endmodule
