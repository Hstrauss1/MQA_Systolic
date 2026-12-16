`timescale 1ns/1ps
// Matched baseline for block_attention_pe. One internal FP32 state and
// the same serialized result stream, with no intermediate block merge.
module block_serial_pe #(parameter LANES=4) (
    input wire clk, reset,
    input wire start_valid, output wire start_ready, input wire last,
    input wire qk_valid, output wire qk_ready,
    input wire [16*LANES-1:0] q, k,
    input wire v_valid, output wire v_ready,
    input wire [16*LANES-1:0] v,
    output wire out_valid, input wire out_ready, output wire out_last,
    output wire [31:0] out_m, out_l, out_u
);
    localparam BEATS=128/LANES, ADDR=(BEATS>1 ? $clog2(BEATS) : 1);
    localparam KEY=0, RUN=1, EMIT=2;
    reg [1:0] phase;
    reg first, ending;
    reg [6:0] index;
    reg [ADDR-1:0] read_beat, write_beat;
    reg [31:0] local_m, local_l;
    reg [32*LANES-1:0] local_u [0:BEATS-1];
    wire pe_ready, pe_done, write_valid;
    wire [31:0] pe_m, pe_l;
    wire [32*LANES-1:0] pe_u;
    wire [ADDR-1:0] local_address = (phase==EMIT) ? index/LANES : read_beat;
    wire [32*LANES-1:0] read_word = local_u[local_address];
    assign start_ready = phase==KEY && pe_ready;
    attention_pe #(.PIPE_EXP(1),.LANES(LANES),.DOT_LANES(LANES),.OVERLAP(1)) pe(
        .clk(clk),.reset(reset),.start_valid(phase==KEY && start_valid),
        .start_ready(pe_ready),.first(first),.m_in(local_m),.l_in(local_l),
        .qk_valid(qk_valid),.qk_ready(qk_ready),.q(q),.k(k),
        .uv_valid(v_valid),.uv_ready(v_ready),.u_in(read_word),.v(v),
        .u_valid(write_valid),.u_ready(1'b1),.u_out(pe_u),
        .done_valid(pe_done),.done_ready(1'b1),.m_out(pe_m),.l_out(pe_l),.score()
    );
    assign out_valid = !reset && phase==EMIT;
    assign out_last = out_valid && index==127;
    assign out_m = local_m;
    assign out_l = local_l;
    assign out_u = read_word[(index%LANES)*32+:32];
    always @(posedge clk) begin
        if (reset) begin
            phase<=KEY; first<=1;
        end else case (phase)
            KEY: if (start_valid && pe_ready) begin
                phase<=RUN; ending<=last; read_beat<=0; write_beat<=0;
            end
            RUN: begin
                if (v_valid && v_ready) read_beat<=read_beat+1'b1;
                if (write_valid) begin
                    local_u[write_beat]<=pe_u;
                    write_beat<=write_beat+1'b1;
                end
                if (pe_done) begin
                    local_m<=pe_m; local_l<=pe_l; first<=ending;
                    index<=0; phase<=ending ? EMIT : KEY;
                end
            end
            EMIT: if (out_ready) begin
                if (index==127) phase<=KEY;
                else index<=index+1'b1;
            end
            default: phase<=KEY;
        endcase
    end
endmodule
