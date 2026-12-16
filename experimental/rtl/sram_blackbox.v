// Optional synthesis declaration when the tool does not read the macro .lib.
// Simulation uses sram_model.sv instead.
(* blackbox *)
module fakeram45_32x64(
    input wire clk, ce_in, we_in,
    input wire [4:0] addr_in,
    input wire [63:0] wd_in, w_mask_in,
    output wire [63:0] rd_out
);
endmodule
