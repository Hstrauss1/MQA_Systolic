`timescale 1ns/1ps
// One query head, one live tuple, one token per PE. STATE_BITS >= 32,
// COLUMNS >= 1. Synchronous active-high reset aborts the current job.
module carry_row #(
    parameter integer COLUMNS = 4,
    parameter integer STATE_BITS = 32,
    parameter integer ALTERNATE = 0
) (
    input  wire                  clk,
    input  wire                  reset,
    input  wire                  start_valid,
    output wire                  start_ready,
    input  wire [31:0]           token_count,
    input  wire [STATE_BITS-1:0] seed,
    input  wire                  kv_valid,
    output wire                  kv_ready,
    input  wire [31:0]           kv_tag,
    output wire                  trace_valid,
    input  wire                  trace_ready,
    output wire [31:0]           trace_column,
    output wire                  trace_reverse,
    output wire [31:0]           trace_tag,
    output wire [STATE_BITS-1:0] trace_state,
    output wire                  result_valid,
    input  wire                  result_ready,
    output reg  [STATE_BITS-1:0] result
);
    localparam IDLE=3'd0, LOAD=3'd1, RUN=3'd2, TURN=3'd3, DONE=3'd4;
    reg [2:0] phase;
    reg [31:0] remaining, load_index, column;
    reg reverse;
    reg [31:0] tag [0:COLUMNS-1];
    reg [STATE_BITS-1:0] carry [0:COLUMNS-1];
    wire [STATE_BITS-1:0] updated [0:COLUMNS-1];
    wire [31:0] load_column = reverse ? COLUMNS-1-load_index : load_index;
    wire edge_hit = reverse ? column == 0 : column == COLUMNS-1;
    assign start_ready = !reset && phase == IDLE;
    assign kv_ready = !reset && phase == LOAD;
    assign trace_valid = !reset && phase == RUN;
    assign result_valid = !reset && phase == DONE;
    assign trace_column = column;
    assign trace_reverse = reverse;
    assign trace_tag = tag[column];
    assign trace_state = updated[column];

    // Token tags arrive in *logical* sequence order even on reverse passes.
    // The return path at a tile boundary is the only end-to-end carry wire.
    genvar i;
    generate for (i=0; i<COLUMNS; i=i+1) begin : pe
        localparam integer LEFT = (i == 0) ? 0 : i-1;
        localparam integer RIGHT = (i == COLUMNS-1) ? COLUMNS-1 : i+1;
        // Order-sensitive stand-in, NOT an attention arithmetic block.
        assign updated[i] = {carry[i][STATE_BITS-2:0], carry[i][STATE_BITS-1]}
                          ^ {{(STATE_BITS-32){1'b0}}, tag[i]};
        // Tags and inactive state need no reset. Each is written before use.
        always @(posedge clk) begin
            if (kv_ready && kv_valid && load_column == i)
                tag[i] <= kv_tag;
            if (start_ready && start_valid && i == 0)
                carry[i] <= seed;
            else if (trace_valid && trace_ready) begin
                if (edge_hit && column == i)
                    carry[i] <= updated[i];
                else if (!reverse && i > 0 && column == LEFT)
                    carry[i] <= updated[LEFT];
                else if (ALTERNATE && reverse && i < COLUMNS-1 && column == RIGHT)
                    carry[i] <= updated[RIGHT];
            end else if (!reset && phase == TURN && !ALTERNATE && i == 0)
                carry[i] <= carry[COLUMNS-1];
        end
    end endgenerate

    always @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            remaining <= 0;
            load_index <= 0;
            column <= 0;
            reverse <= 0;
            result <= 0;
        end else case (phase)
            IDLE: if (start_valid) begin
                remaining <= token_count;
                result <= seed;
                column <= 0;
                reverse <= 0;
                load_index <= 0;
                phase <= token_count == 0 ? DONE : LOAD;
            end
            LOAD: if (kv_valid) begin
                if (load_index+1 == remaining || load_index+1 == COLUMNS) begin
                    load_index <= 0;
                    phase <= RUN;
                end else load_index <= load_index+1;
            end
            RUN: if (trace_ready) begin
                remaining <= remaining-1;
                if (remaining == 1) begin
                    result <= trace_state;
                    phase <= DONE;
                end else if (edge_hit)
                    phase <= TURN;
                else
                    column <= reverse ? column-1 : column+1;
            end
            TURN: begin
                // Alternate mode retains the tuple where the last tile ended.
                if (ALTERNATE) reverse <= !reverse;
                else column <= 0;
                phase <= LOAD;
            end
            DONE: if (result_ready) phase <= IDLE;
            default: phase <= IDLE;
        endcase
    end
endmodule
