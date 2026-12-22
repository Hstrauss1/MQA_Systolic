// Drive exactly the SRAM requests from kvphy, including partial Q lanes.
// Invalid input lanes are held at zero for reproducible activity traces.
`timescale 1ns/1ps
module tb_kvphy;
    reg clk=0,reset=1,start=0;
    reg [127:0] q_in,k_in,v_in;
    reg [15:0] Q[0:1023],K[0:511],V[0:511];
    wire ready,done,load,pass_idx,out_valid;
    wire [4:0] kv_addr,out_idx;
    wire [3:0] q_en;
    wire [27:0] q_idx;
    wire [1:0] out_tag;
    wire [255:0] u_out;
    wire [63:0] m_out,l_out;
    integer causal,decode,fd,t,h,j,at;
    kvphy dut(
        clk,reset,start,causal[0],decode[0],q_in,k_in,v_in,ready,done,load,pass_idx,
        kv_addr,q_en,q_idx,out_valid,out_tag,out_idx,u_out,m_out,l_out);
    always #6 clk=~clk;

    // Check state crossing each boundary as well as end-to-end output.
    // The testbench may also drive a mapped netlist with -DPORTS_ONLY.
    always @(posedge clk) if(!reset && !start && !done) begin
        if(load)
            $fdisplay(fd,"K %0d %0d %0d",t,pass_idx,kv_addr);
        for(integer lane=0;lane<4;lane=lane+1)
            if(q_en[lane])
                $fdisplay(fd,"Q %0d %0d %0d %0d",t,pass_idx,lane,q_idx[7*lane+:7]);
`ifndef PORTS_ONLY
        if(dut.save)
            $fdisplay(fd,"S %0d %0d %0d %0d %h %h %h",t,pass_idx,out_tag,out_idx,m_out,l_out,u_out);
        if(dut.launch0)
            $fdisplay(fd,"A %0d %0d %0d %h %h %h %h",t,pass_idx,out_tag,
                dut.head[0].left.upper.score,dut.head[0].right.upper.score,
                dut.head[1].left.upper.score,dut.head[1].right.upper.score);
`endif
        if(out_valid)
            $fdisplay(fd,"O %0d %0d %0d %0d %h %h %h",t,pass_idx,out_tag,out_idx,m_out,l_out,u_out);
    end

    initial begin
        if(!$value$plusargs("causal=%d",causal) || !$value$plusargs("decode=%d",decode))
            $fatal(1,"configuration");
        fd=$fopen("events.txt","w");
        $readmemh("q.hex",Q);
        $readmemh("k.hex",K);
        $readmemh("v.hex",V);
        q_in=0; k_in=0; v_in=0;
        if($test$plusargs("vcd")) begin
            $dumpfile("ports.vcd");
            $dumpvars(1,dut);
        end
        repeat(3) @(negedge clk);
        if(!ready) $fatal(1,"reset");
        reset=0; start=1;
        @(negedge clk);
        start=0; t=0;
        while(!done) begin
            q_in=0; k_in=0; v_in=0;
            if(load) begin
                for(h=0;h<2;h=h+1) begin
                    at=(pass_idx*2+h)*128;
                    for(j=0;j<4;j=j+1) begin
                        k_in[64*h+16*j+:16]=K[at+kv_addr+32*j];
                        v_in[64*h+16*j+:16]=V[at+4*kv_addr+j];
                    end
                end
            end
            for(h=0;h<2;h=h+1) begin
                for(j=0;j<4;j=j+1) if(q_en[j]) begin
                    at=(h*4+j)*128;
                    q_in[64*h+16*j+:16]=Q[at+q_idx[7*j+:7]];
                end
            end
            @(negedge clk); t=t+1;
            if(t>6000) $fatal(1,"timeout");
        end
        $fdisplay(fd,"F %0d",t);
        $fclose(fd);
        $finish;
    end
endmodule
