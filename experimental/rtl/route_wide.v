// The 8-lane version shares pins across non-overlapping QK and V phases.
// Each ready signal is high only in its corresponding phase. Drive qv
// with Q in the dot-product phase and V in the value phase.
module route_wide (
    input wire clk, reset,
    input wire start_valid, output wire start_ready, input wire last,
    input wire qk_valid, output wire qk_ready,
    input wire [127:0] qv, k,
    input wire v_valid, output wire v_ready,
    output wire out_valid, input wire out_ready, output wire out_last,
    output wire [31:0] out_m, out_l, out_u
);
`ifdef SERIAL
    block_serial_pe #(.LANES(8)) core (
`elsif SRAM_SERIAL
    block_sram_serial #(.LANES(8)) core (
`elsif SRAM_TOP
    block_sram_pe #(.LANES(8)) core (
`else
    block_attention_pe #(.LANES(8)) core (
`endif
        .clk(clk),.reset(reset),.start_valid(start_valid),.start_ready(start_ready),
        .last(last),.qk_valid(qk_valid),.qk_ready(qk_ready),.q(qv),.k(k),
        .v_valid(v_valid),.v_ready(v_ready),.v(qv),.out_valid(out_valid),
        .out_ready(out_ready),.out_last(out_last),.out_m(out_m),.out_l(out_l),.out_u(out_u)
    );
endmodule
