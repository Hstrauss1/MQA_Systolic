// Isolated delivery probe. One registered FP16 vector is broadcast
// from a single source to every enabled query column each clock. A shifted
// mask keeps the receivers independent. Only the parity is observed off-chip.
module kv_broadcast_probe #(parameter C=326, BITS=16) (
    input wire clk, valid, shift, mask_in,
    input wire [BITS-1:0] data,
    output reg parity
);
    reg [C-1:0] mask;
    reg [BITS-1:0] source;
    reg source_valid;
    reg [C-1:0] observed;
    always @(posedge clk) begin
        if (shift) mask<={mask[C-2:0],mask_in};
        source<=data;
        source_valid<=valid;
        parity<=^observed;
    end
    genvar i;
    generate for (i=0;i<C;i=i+1) begin: column
        reg [BITS-1:0] received;
        always @(posedge clk) begin
            if (source_valid && mask[i]) received<=source;
            observed[i]<=^received;
        end
    end endgenerate
endmodule
