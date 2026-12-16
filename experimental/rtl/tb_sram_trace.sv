`timescale 1ns/1ps
// Replay the linked PE's no-stall phase schedule on its exact payload wrapper.
// One complete warm-up slot, followed by twelve measured slots. Hold input
// words on idle beats as in linked_power.exercise_link.
module tb_sram_trace #(parameter W=4);
    localparam B=128/W, A=$clog2(B), II=15+W+3*B, N=13;
    reg clk=0,reset=1,start=0,take_q=0,take_uv=0,send_u=0;
    reg [A-1:0] rq=0,ru=0,wu=0;
    reg [16*W-1:0] q_in=0,qs[0:N*B-1];
    reg [32*W-1:0] u_in=0,us[0:N*B-1];
    wire [16*W-1:0] old_q;
    wire [32*W-1:0] old_u;
    payload_sram #(.W(W)) dut(.*);
    always #2.5 clk=!clk;
    integer f,i,t,slot;
    integer sample=-1;
    genvar g;
    generate for(g=0;g<(W==4 ? 3 : 4);g=g+1) begin : trace
        always @(posedge clk) if(sample>=0)
            $display("PIN %0d %0d %b %b %h %h",sample,g,
                dut.bank[g].mem.ce_in,dut.bank[g].mem.we_in,
                dut.bank[g].mem.addr_in,dut.bank[g].mem.wd_in);
    end endgenerate
    always @(posedge clk) begin
        if(take_q) rq<=rq+1'b1;
        if(take_uv) ru<=ru+1'b1;
        if(send_u) wu<=wu+1'b1;
        if(slot>0 && take_q && old_q!==qs[(slot-1)*B+rq]) $fatal(1,"old Q mismatch");
        if(slot>0 && take_uv && old_u!==us[(slot-1)*B+ru]) $fatal(1,"old U mismatch");
    end
    initial begin
        f=$fopen("sram.in","r");
        for(i=0;i<N*B;i=i+1)
            if($fscanf(f,"%h %h",qs[i],us[i])!=2) $fatal(1,"bad data");
        $fclose(f);
        repeat(3) @(negedge clk);
        reset=0;
        for(slot=0;slot<N;slot=slot+1) for(t=0;t<II;t=t+1) begin
            sample=slot*II+t;
            start=t==0;
            take_q=t>=1 && t<=B;
            take_uv=t>=II-2*B-3 && t<II-3 && (t-(II-2*B-3))%2==0;
            send_u=t>=II-2*B && (t-(II-2*B))%2==0;
            if(take_q) q_in=qs[slot*B+rq];
            if(send_u) u_in=us[slot*B+wu];
            @(negedge clk);
        end
        $display("PASS");
        $finish;
    end
endmodule
module tb_sr4; tb_sram_trace #(.W(4)) trace(); endmodule
module tb_sr8; tb_sram_trace #(.W(8)) trace(); endmodule
