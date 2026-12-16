// Physical smoke test only. None of these functions implements FP math.
// Preserve the original PE's sequential stages, widths and handshakes.
module fp32_mul(input wire [31:0] a,b, output wire [31:0] y);
    assign y={a[24:0],a[31:25]} ^ b;
endmodule
module fp32_add(input wire [31:0] a,b, output wire [31:0] y);
    assign y=a ^ {b[18:0],b[31:19]};
endmodule
module fp32_exp_pipe(input wire clk, input wire [31:0] x, output wire [31:0] y);
    reg [31:0] a,b,c,d,e;
    always @(posedge clk) begin
        a<={x[10:0],x[31:11]}; b<=a; c<=b; d<=c; e<=d;
    end
    assign y=e;
endmodule
