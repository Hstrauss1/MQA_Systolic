`timescale 1ns/1ps
module tb_kvfastbase;
    reg clk=0,reset=1,start=0;
    integer causal,decode,fd,tick,addr,k_words,v_words;
    reg [127:0] q_in=0,k_in=0,v_in=0;
    reg [127:0] km[0:63],vm[0:63],qm[0:127];
    wire ready,done,load,load_v,pass_idx,q_en,out_valid;
    wire [4:0] kv_addr,q_idx,out_idx;
    wire [1:0] q_tag,out_tag;
    wire [255:0] u_out;
    wire [63:0] m_out,l_out;

    kvfastbase dut(clk,reset,start,causal[0],decode[0],q_in,k_in,v_in,ready,done,
                   load,load_v,pass_idx,kv_addr,q_en,q_tag,q_idx,out_valid,out_tag,
                   out_idx,u_out,m_out,l_out);
    always #6 clk=~clk;

`ifndef PORTS_ONLY
    genvar j,g;
    generate for(j=0;j<2;j=j+1) begin: site_monitor
        for(g=0;g<2;g=g+1) begin: head_monitor
            always @(posedge clk) if(!reset && dut.launch[j])
                $fdisplay(fd,"D %0d %0d %0d %0d %08h",tick,g,dut.cq[j],dut.ck[j],
                          dut.site[j].head[g].score);
        end
    end endgenerate
`endif

    initial begin
        if(!$value$plusargs("causal=%d",causal) ||
           !$value$plusargs("decode=%d",decode)) $fatal(1,"configuration");
        fd=$fopen("events.txt","w");
        $readmemh("q.hex",qm);
        $readmemh("k.hex",km);
        $readmemh("v.hex",vm);
        if($test$plusargs("vcd")) begin
            $dumpfile("ports.vcd");
            $dumpvars(1,dut);
        end
        repeat(3) @(negedge clk);
        reset=0; start=1;
        @(negedge clk); start=0;
        tick=0; k_words=0; v_words=0;
        while(!done) begin
            q_in=0; k_in=0; v_in=0;
            if(^{load,load_v,q_en,out_valid,done}===1'bx)
                $fatal(1,"Unknown control");
            if(128*load+128*load_v+128*q_en>256) $fatal(1,"Input exceeds 256b");
            if(load) begin
                addr={pass_idx,kv_addr};
                if(addr!==k_words) $fatal(1,"K order");
                k_words=k_words+1;
                k_in=km[addr];
                $fdisplay(fd,"K %0d %0d",tick,addr);
            end
            if(load_v) begin
                addr={pass_idx,kv_addr};
                if(addr!==v_words) $fatal(1,"V order");
                v_words=v_words+1;
                v_in=vm[addr];
            end
            if(q_en) begin
                addr={q_tag,q_idx};
                q_in=qm[addr];
                $fdisplay(fd,"Q %0d %0d",tick,addr);
            end
            if(out_valid)
                $fdisplay(fd,"O %0d %0d %0d %016h %016h %064h",
                          tick,out_tag,out_idx,m_out,l_out,u_out);
            @(negedge clk);
            tick=tick+1;
            if(tick>2000) $fatal(1,"test timed out");
        end
        if(done!==1 || k_words!=64 || v_words!=64) $fatal(1,"Incomplete transfer");
        $fdisplay(fd,"F %0d",tick);
        $fclose(fd);
        $finish;
    end
endmodule
