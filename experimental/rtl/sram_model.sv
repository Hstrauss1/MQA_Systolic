`timescale 1ns/1ps
`define SRAM_CHECK
// Test-only functional contract for the single-port macro. The SRAM output
// becomes unknown after writes or inactive cycles to expose stale reads.
module fakeram45_32x64(
    input wire clk, ce_in, we_in,
    input wire [4:0] addr_in,
    input wire [63:0] wd_in, w_mask_in,
    output reg [63:0] rd_out
);
    reg [63:0] words [0:31];
    always @(posedge clk) begin
        if(ce_in && (we_in===1'bx || ^addr_in===1'bx)) $fatal(1,"Undefined SRAM request");
        if(ce_in && !we_in) rd_out<=#0.188 words[addr_in];
        else rd_out<=#0.188 64'bx;
        if(ce_in && we_in) begin
            if(w_mask_in!==64'hffffffffffffffff) $fatal(1,"Expected full word");
            words[addr_in]<=wd_in;
        end
    end
endmodule
