`timescale 1ns/1ps
// A complete prefill, including successive commands without intervening reset.
// The source appends zero rows at the end of the final eight-row group.
module tb_page_sequence;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] pages=0;
    reg [63:0] k_in=0,v_in=0,q_in=0;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index;
    wire [31:0] out_m,out_l;
    wire [127:0] out_u;
    wire [209:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    reg [209:0] held;
    reg locked;
    `PAGE_TOP dut(.*);
    always #3 clk=!clk;
    integer fd,o,i,t=0,g,ik,iq,io,groups,stress,origin;
    integer kv_total=0,q_total=0,out_total=0,paused=0;
    reg [63:0] keys[0:4095],vals[0:4095],queries[0:4095];
    reg [31:0] rng=32'h893c8762;
    always @(posedge clk) begin
        t<=t+1;
        if(t>900000) $fatal(1,"sequence timeout");
    end
    initial begin
        if($test$plusargs("vcd")) begin
            $dumpfile("prefill.vcd");
            $dumpvars(0,dut.clk,dut.reset,dut.start_valid,dut.pages,dut.kv_valid,
                dut.k_in,dut.v_in,dut.q_valid,dut.q_in,dut.out_ready);
        end
        fd=$fopen("sequence.in","r"); o=$fopen("sequence.out","w");
        if(!fd || !o || $fscanf(fd,"%d %d",groups,stress)!=2 || groups<2 || groups>16)
            $fatal(1,"bad sequence");
        for(i=0;i<groups*256;i=i+1)
            if($fscanf(fd,"%h %h %h",keys[i],vals[i],queries[i])!=3) $fatal(1,"short data");
        $fclose(fd);
        repeat(3) @(negedge clk);
        // Reject an empty command. In the stress test, interrupt a command
        // after an old state was saved and KV replacement has started.
        reset=0;
        if(stress) begin
            pages=0; start_valid=1;
            @(posedge clk); if(start_ready!==0) $fatal(1,"accepted zero pages");
            @(negedge clk);
            pages=groups;
            @(posedge clk); if(start_ready!==1) $fatal(1,"abort setup");
            @(negedge clk); start_valid=0; ik=0; iq=0;
            while(ik<320) begin
                kv_valid=kv_ready; q_valid=q_ready;
                if(kv_valid) begin k_in=keys[ik]; v_in=vals[ik]; end
                if(q_valid) q_in=queries[256*(groups-1)+iq];
                @(posedge clk);
                if(kv_valid && kv_ready) ik=ik+1;
                if(q_valid && q_ready) iq=iq+1;
                @(negedge clk);
            end
            if(iq!=256) $fatal(1,"abort before Q");
            reset=1; kv_valid=0; q_valid=0;
            repeat(2) @(negedge clk);
            reset=0;
        end
        origin=t;
        for(g=1;g<=groups;g=g+1) begin
            start_valid=1; pages=g; kv_valid=0; q_valid=0; out_ready=0;
            @(posedge clk);
            if(start_ready!==1 || out_valid!==0) $fatal(1,"command boundary %0d",g);
            @(negedge clk); start_valid=0; ik=0; iq=0; io=0; locked=0;
            while(io<264) begin
                rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
                kv_valid=kv_ready && (!stress || rng[2:0]==0);
                q_valid=q_ready && (!stress || rng[4:3]!=0);
                out_ready=!stress || rng[6:5]==0;
                if(kv_valid) begin k_in=keys[ik]; v_in=vals[ik]; end
                if(q_valid) q_in=queries[256*(g-1)+iq];
                @(posedge clk);
                if(^{kv_ready,q_ready,out_valid,done}===1'bx) $fatal(1,"unknown control");
                if((kv_ready && q_ready) || (out_valid && (kv_ready || q_ready)))
                    $fatal(1,"shared link conflict");
                if(kv_valid && kv_ready) ik=ik+1;
                else if(kv_ready) paused=paused+1;
                if(q_valid && q_ready) iq=iq+1;
                else if(q_ready) paused=paused+1;
                if(out_valid && !out_ready) paused=paused+1;
                if(locked && (!out_valid || held!==packet)) $fatal(1,"output changed");
                held=packet; locked=out_valid && !out_ready;
                if(done!==(out_valid && out_ready && io==263)) $fatal(1,"done mismatch");
                if(out_valid && out_ready) begin
                    if(^packet===1'bx || out_index!=io/33 || out_meta!=(io%33==0) ||
                       out_last!=(io%33==32)) $fatal(1,"bad output %0d",io);
                    $fwrite(o,"O %0d %h %h %h\n",out_total+io,out_m,out_l,out_u);
                    io=io+1;
                end
                @(negedge clk);
            end
            if(ik!=256*g || iq!=256 || io!=264 || !start_ready) $fatal(1,"transfer count");
            kv_total=kv_total+ik; q_total=q_total+iq; out_total=out_total+io;
            $fwrite(o,"C %0d %0d\n",g,t-origin);
        end
        $fwrite(o,"T %0d %0d %0d %0d %0d\n",t-origin,kv_total,q_total,out_total,paused);
        $fclose(o); $display("PASS"); $finish;
    end
endmodule
