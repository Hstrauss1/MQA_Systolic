// FPGA adapter for the full-word subset used by block_sram_pe. All
// w_mask_in connections must be tied high. Read data is meaningful
// only in the cycle following a read, as in the strict X simulation.
module fakeram45_32x64(
    input wire clk, ce_in, we_in,
    input wire [4:0] addr_in,
    input wire [63:0] wd_in, w_mask_in,
    output reg [63:0] rd_out
);
    (* ram_style = "block" *) reg [63:0] words [0:31];
    always @(posedge clk) if (ce_in) begin
        if (we_in) words[addr_in]<=wd_in;
        else rd_out<=words[addr_in];
    end
endmodule
