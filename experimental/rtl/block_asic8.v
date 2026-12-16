// Fixed 8-lane tops for map_cells.run, which uses default parameters.
`define WIDE_TOP(name,core) \
module name ( \
    input wire clk,reset,start_valid,last,qk_valid,v_valid,out_ready, \
    input wire [127:0] q,k,v, \
    output wire start_ready,qk_ready,v_ready,out_valid,out_last, \
    output wire [31:0] out_m,out_l,out_u \
); \
    core #(.LANES(8)) dut( \
        .clk(clk),.reset(reset),.start_valid(start_valid),.last(last), \
        .qk_valid(qk_valid),.v_valid(v_valid),.out_ready(out_ready), \
        .q(q),.k(k),.v(v),.start_ready(start_ready),.qk_ready(qk_ready), \
        .v_ready(v_ready),.out_valid(out_valid),.out_last(out_last), \
        .out_m(out_m),.out_l(out_l),.out_u(out_u) \
    ); \
endmodule
`WIDE_TOP(block_serial8,block_serial_pe)
`WIDE_TOP(block_merge8,block_attention_pe)
`undef WIDE_TOP
