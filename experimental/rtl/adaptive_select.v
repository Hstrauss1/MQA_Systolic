`timescale 1ns/1ps
// Streaming unsigned lexicographic minimum of (cycles, id).
// Send one or more candidates per workload and assert in_last on the final one.
// ID 0 = spill, 1 = grouped, 2 = hybrid. All-ones cycles means unavailable.
module adaptive_select (
    input  wire        clk,
    input  wire        reset,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [1:0]  in_id,
    input  wire [63:0] in_cycles,
    input  wire        in_last,
    output wire        result_valid,
    input  wire        result_ready,
    output wire [1:0]  result_id,
    output wire [63:0] result_cycles,
    output wire        result_available
);
    // The same registers hold the partial minimum and the completed result.
    reg [1:0] best_id;
    reg [63:0] best_cycles;
    reg partial_valid;
    reg pending;

    wire wins = !partial_valid || in_cycles < best_cycles ||
                (in_cycles == best_cycles && in_id < best_id);
    assign in_ready = !reset && (!pending || result_ready);
    assign result_valid = !reset && pending;
    assign result_id = best_id;
    assign result_cycles = best_cycles;
    assign result_available = result_valid && (best_cycles != 64'hffffffffffffffff);

    always @(posedge clk) begin
        if (reset) begin
            partial_valid <= 1'b0;
            pending <= 1'b0;
            best_id <= 0;
            best_cycles <= 0;
        end else if (in_valid && in_ready) begin
            // A retiring result may be replaced by the next job's first beat.
            if (wins) begin
                best_id <= in_id;
                best_cycles <= in_cycles;
            end
            partial_valid <= !in_last;
            pending <= in_last;
        end else if (result_ready) begin
            pending <= 1'b0;
        end
    end
endmodule
