// Drive the corrected distributed-storage and 1RW designs in lockstep.
`timescale 1ns/1ps
module tb_mem4; compare_mem #(.W(4)) test(); endmodule
module tb_mem8; compare_mem #(.W(8)) test(); endmodule
module compare_mem #(parameter W=4);
    tb_block_attention_pe #(.W(W),.B(32)) driver();
    wire start_ready, qk_ready, v_ready, out_valid, out_last;
    wire [31:0] out_m, out_l, out_u;
    block_sram_pe #(.LANES(W),.BLOCK(32)) dut (
        .clk(driver.clk),.reset(driver.reset),.start_valid(driver.start_valid),
        .start_ready(start_ready),.last(driver.last),.qk_valid(driver.qk_valid),
        .qk_ready(qk_ready),.q(driver.q),.k(driver.k),.v_valid(driver.v_valid),
        .v_ready(v_ready),.v(driver.v),.out_valid(out_valid),.out_ready(driver.out_ready),
        .out_last(out_last),.out_m(out_m),.out_l(out_l),.out_u(out_u)
    );
    always @(posedge driver.clk) if (!driver.reset) begin
        if ({start_ready,qk_ready,v_ready,out_valid,out_last} !==
            {driver.start_ready,driver.qk_ready,driver.v_ready,driver.out_valid,driver.out_last})
            $fatal(1,"Handshake mismatch t=%d",driver.tick);
        if (out_valid && {out_m,out_l,out_u}!=={driver.out_m,driver.out_l,driver.out_u})
            $fatal(1,"Output mismatch t=%d i=%d",driver.tick,dut.index);
        if (dut.write_valid && dut.pe_u!==driver.dut.pe_u)
            $fatal(1,"Local update t=%d key=%d beat=%d",driver.tick,driver.t,dut.write_beat);
        if (dut.phase==dut.MERGE && dut.index>=2 && dut.merged_word!==driver.dut.merged_word)
            $fatal(1,"Merge mismatch t=%d key=%d i=%d",driver.tick,driver.t,dut.index);
    end
endmodule
