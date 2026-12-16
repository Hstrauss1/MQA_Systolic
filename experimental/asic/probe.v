// Small structural flow check. This is not an attention workload.
module flow_probe(clk, reset, enable, wr, address, data, mask, rd, sampled);
  input clk, reset, enable, wr;
  input [4:0] address;
  input [63:0] data, mask;
  output [63:0] rd;
  output [7:0] sampled;
  wire clear_n, ce;
  INV_X1 u0 (.A(reset), .ZN(clear_n));
  AND2_X1 u1 (.A1(clear_n), .A2(enable), .ZN(ce));
  fakeram45_32x64 bank (.clk(clk), .ce_in(ce), .we_in(wr), .addr_in(address),
                        .wd_in(data), .w_mask_in(mask), .rd_out(rd));
  DFF_X1 r0 (.CK(clk), .D(rd[0]), .Q(sampled[0]));
  DFF_X1 r1 (.CK(clk), .D(rd[1]), .Q(sampled[1]));
  DFF_X1 r2 (.CK(clk), .D(rd[2]), .Q(sampled[2]));
  DFF_X1 r3 (.CK(clk), .D(rd[3]), .Q(sampled[3]));
  DFF_X1 r4 (.CK(clk), .D(rd[4]), .Q(sampled[4]));
  DFF_X1 r5 (.CK(clk), .D(rd[5]), .Q(sampled[5]));
  DFF_X1 r6 (.CK(clk), .D(rd[6]), .Q(sampled[6]));
  DFF_X1 r7 (.CK(clk), .D(rd[7]), .Q(sampled[7]));
endmodule
