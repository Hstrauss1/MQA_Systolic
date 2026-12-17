`timescale 1ns/1ps
// Common ready/valid driver. Source, transport width and causal extent
// are identical for the striped and expanded cached implementations.
module tb_page;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] pages=0;
    reg [63:0] k_in=0,v_in=0,q_in=0;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index;
    wire [31:0] out_m,out_l;
    wire [127:0] out_u;
    wire [209:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    reg [209:0] held;
    reg locked=0;
    `PAGE_TOP dut(.*);
    always #3 clk=!clk;
    integer fd,o,i,t=0,ik=0,iq=0,io=0,stall,origin=0,kw=0,qw=0,ow=0;
    integer n;
    reg [63:0] keys[0:65535],vals[0:65535],queries[0:255];
    reg [31:0] rng;
    always @(posedge clk) begin
        t<=t+1;
        if(t>3000000) $fatal(1,"timeout");
    end
    initial begin
        if($test$plusargs("vcd")) begin
            $dumpfile("inputs.vcd");
            $dumpvars(0,dut.clk,dut.reset,dut.start_valid,dut.pages,dut.kv_valid,
                dut.k_in,dut.v_in,dut.q_valid,dut.q_in,dut.out_ready);
        end
        fd=$fopen("page.in","r"); o=$fopen("page.out","w");
        if(!fd || !o || $fscanf(fd,"%d %d %d",n,stall,rng)!=3 || n<1 || n>256)
            $fatal(1,"input");
        for(i=0;i<n*256;i=i+1)
            if($fscanf(fd,"%h %h",keys[i],vals[i])!=2) $fatal(1,"short KV");
        for(i=0;i<256;i=i+1)
            if($fscanf(fd,"%h",queries[i])!=1) $fatal(1,"short Q");
        $fclose(fd);
        repeat(3) @(negedge clk);
        reset=0; start_valid=1; pages=n;
        @(posedge clk); if(start_ready!==1) $fatal(1,"command");
        @(negedge clk); start_valid=0; origin=t;
        while(io<264) begin
            rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
            kv_valid=kv_ready && (!stall || rng[2:1]!=0);
            q_valid=q_ready && (!stall || rng[4:3]!=0);
            out_ready=!stall || rng[8:6]>=3;
            if(stall && !locked && (out_meta || out_last)) out_ready=0;
            if(kv_valid) begin k_in=keys[ik]; v_in=vals[ik]; end
            if(q_valid) q_in=queries[iq];
            @(posedge clk);
            if(^{kv_ready,q_ready,out_valid,done}===1'bx) $fatal(1,"unknown control");
            if(kv_ready && q_ready) $fatal(1,"overlapping input requests");
            if(kv_valid && kv_ready) begin
                if(ik>=n*256 || (ik>=256 && iq<256)) $fatal(1,"out-of-order KV");
                if(ik%256==0) $fwrite(o,"P %0d %0d\n",ik/256,t-origin);
                ik=ik+1;
            end
            if(q_valid && q_ready) begin
                if(iq>=256 || ik!=256) $fatal(1,"out-of-order Q");
                iq=iq+1;
            end
            if(kv_ready && !kv_valid) kw=kw+1;
            if(q_ready && !q_valid) qw=qw+1;
            if(out_valid && !out_ready) ow=ow+1;
            if(locked && (!out_valid || held!==packet)) $fatal(1,"unstable output");
            held=packet; locked=out_valid && !out_ready;
            if(done!==(out_valid && out_ready && io==263)) $fatal(1,"done");
            if(out_valid && out_ready) begin
                if(^packet===1'bx || out_index!=io/33 || out_meta!=(io%33==0) ||
                   out_last!=(io%33==32)) $fatal(1,"bad output %0d row %0d",io,out_index);
                $fwrite(o,"O %0d %h %h %h\n",io,out_m,out_l,out_u);
                io=io+1;
            end
            @(negedge clk);
        end
        if(ik!=256*n || iq!=256 || io!=264 || !start_ready) $fatal(1,"transfer count");
        $fwrite(o,"T %0d %0d %0d %0d %0d %0d %0d\n",t-origin,ik,iq,io,kw,qw,ow);
        $fclose(o); $display("PASS"); $finish;
    end
`ifdef TRACE_WAVE
    // The internal traces are checked independently of the final rows.
    integer w;
    // Scores, metadata and payloads can each be on different pages from
    // the current launch. Advance each stream at its own Q7 K7 boundary.
    integer score_page=0,meta_page=0,write_page=0;
    initial w=$fopen("wave.out","w");
    always @(posedge clk) if(!reset) begin
        if($countones(dut.kread)!=2*$countones(dut.fetch) ||
           $countones(dut.qread)!=$countones(dut.fetch)) $fatal(1,"bank conflicts");
        if(dut.launch) $fwrite(w,"Q %0d %0d %0d %0d\n",t-origin,n-dut.remaining,dut.pos,dut.base);
        if(dut.valid[0]) $fwrite(w,"S %0d %0d %0d %0d %h\n",t-origin,score_page,
            dut.qi[15:0],dut.ki[15:0],dut.score[31:0]);
        if(dut.valid[1]) $fwrite(w,"S %0d %0d %0d %0d %h\n",t-origin,score_page,
            dut.qi[31:16],dut.ki[31:16],dut.score[63:32]);
        if(dut.expected_meta) $fwrite(w,"M %0d %0d %0d %0d %h %h\n",t-origin,meta_page,
            dut.mq,dut.mk,dut.final_m,dut.final_l);
        if(dut.commit) $fwrite(w,"U %0d %0d %0d %0d %0d %h\n",t-origin,write_page,
            dut.wq,dut.wk,dut.wb,dut.result);
        if(dut.valid[1] && dut.qi[31:16]==7 && dut.ki[31:16]==7) score_page=score_page+1;
        if(dut.expected_meta && dut.mq==7 && dut.mk==7) meta_page=meta_page+1;
        if(dut.complete) write_page=write_page+1;
    end
`endif
endmodule
