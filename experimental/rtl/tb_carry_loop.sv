`timescale 1ns/1ps
module tb_carry_loop #(parameter REFILL=0);
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] n_tokens=0;
    reg [63:0] k_in,v_in,q_in;
    wire start_ready,kv_ready,q_ready,out_valid,out_last,done;
    wire [15:0] out_index;
    wire [127:0] out_data;
    carry_loop #(.REFILL(REFILL)) dut(.*);
    always #3 clk=!clk;
    integer ticks=0;
    always @(posedge clk) begin
        ticks<=ticks+1;
        if(ticks>65000) $fatal(1,"timeout");
    end
    reg [63:0] keys[0:255],vals[0:255],qs[0:255];
    reg [127:0] outputs[0:31],prior[0:31],external[0:31];
    reg [63:0] meta;
    reg [144:0] held;
    wire [144:0] packet={out_last,out_index,out_data};
    reg lock,hold_k,hold_q;
    reg [31:0] rng=32'h932a471e;
    integer fd,logfd,n,i,j,stalls,trial,abort,origin,pass_start,begin_core;
    integer iq,ik,eo,beat,rq,ru,wu,qr,qw,ur,uw,mr,mw,slots,states;
    integer kr_wait,q_wait,out_wait,refresh,reads,writes,max_r,max_w;
    integer kv_gap,next_kv;
    wire [17:0] bank_ce,bank_we;
    genvar b,l;
    generate for(b=2;b<8;b=b+1) begin : inspect
        assign bank_ce[3*(b-2)]=dut.row[b].qs.ce_in;
        assign bank_we[3*(b-2)]=dut.row[b].qs.we_in;
        for(l=0;l<2;l=l+1) begin : halves
            assign bank_ce[3*(b-2)+1+l]=dut.row[b].half[l].us.ce_in;
            assign bank_we[3*(b-2)+1+l]=dut.row[b].half[l].us.we_in;
        end
    end endgenerate
    initial begin
        if(!$value$plusargs("KV_GAP=%d",kv_gap)) kv_gap=1;
        fd=$fopen("linked.in","r"); logfd=$fopen("loop.out","w");
        if(!fd || !logfd || $fscanf(fd,"%d %d",n,stalls)!=2) $fatal(1,"input");
        for(i=0;i<32*n;i=i+1)
            if($fscanf(fd,"%h %h %h",keys[i],vals[i],qs[i])!=3) $fatal(1,"short vectors");
        repeat(2) @(negedge clk);
        reset=0; start_valid=1; n_tokens=9;
        @(posedge clk); if(start_ready!==0) $fatal(1,"over capacity");
        @(negedge clk); n_tokens=0;
        @(posedge clk); if(start_ready!==0) $fatal(1,"zero length");
        @(negedge clk);
        for(trial=(stalls && n>=7 ? 0 : 1);trial<2;trial=trial+1) begin
            start_valid=1; n_tokens=n;
            @(posedge clk); if(start_ready!==1 || out_valid!==0) $fatal(1,"start");
            @(negedge clk); start_valid=0; n_tokens='x;
            iq=0; ik=0; eo=0; beat=0; lock=0; hold_k=0; hold_q=0; next_kv=0;
            qr=0;qw=0;ur=0;uw=0;mr=0;mw=0;slots=0;states=0;
            abort=0; kr_wait=0; q_wait=0; out_wait=0; refresh=stalls ? 43 : 0;
            max_r=0; max_w=0; pass_start=ticks; origin=ticks;
            while(!done && !abort) begin
                rng=rng^(rng<<13);rng=rng^(rng>>17);rng=rng^(rng<<5);
                kv_valid=hold_k || (ik<32*n && ticks>=next_kv && (!stalls || rng[1:0]!=0));
                q_valid=hold_q || (iq<32*n && (!stalls || rng[3:2]!=0));
                // Also inject gaps specifically on available Q and KV clocks.
                if(stalls && !hold_q && !q_ready) q_valid=0;
                if(stalls && !hold_k && !kv_ready) kv_valid=0;
                out_ready=!stalls || rng[7:5]>=3;
                if(stalls && out_valid && out_last && !lock) out_ready=0;
                if(refresh && out_valid && eo==2 && beat==8) begin
                    out_ready=0;refresh=refresh-1;
                end
                // The warmup leaves different data in SRAM from the
                // scored run, exposing accidental reads of a prior run.
                k_in=kv_valid ? (trial ? keys[ik] : 64'd0) : 'x;
                v_in=kv_valid ? (trial ? vals[ik] : 64'd0) : 'x;
                q_in=q_valid ? (trial ? qs[iq] : 64'd0) : 'x;
                @(posedge clk);
                if(start_ready!==0) $fatal(1,"unexpected idle");
                hold_k=kv_valid && !kv_ready; hold_q=q_valid && !q_ready;
                if(kv_ready) begin
                    if(kv_valid) begin
                        if(!dut.refill_ready) begin
                            if(dut.base+dut.col!=ik/32 || dut.addr!=ik%32) $fatal(1,"KV order");
                        end else if((dut.replace==1 ? dut.base+2 : dut.retire_base+3)!=ik/32 ||
                                    dut.wu>ik%32+1) $fatal(1,"refill order");
                        next_kv=ticks+kv_gap;
                        ik=ik+1;
                    end else kr_wait=kr_wait+1;
                end
                if(q_ready) begin
                    if(q_valid) iq=iq+1; else q_wait=q_wait+1;
                end
                if(lock && (!out_valid || held!==packet)) $fatal(1,"unstable terminal payload");
                lock=out_valid && !out_ready; held=packet;
                if(out_valid) begin
                    if(out_index!==eo || out_last!==(beat==32) || ^out_data===1'bx) $fatal(1,"bad output");
                    if(!out_ready) out_wait=out_wait+1;
                    else if(out_last) begin
                        if(trial) begin
                            $fwrite(logfd,"F %0d %h %h",eo,out_data[63:32],out_data[31:0]);
                            for(j=0;j<32;j=j+1) $fwrite(logfd," %h",external[j]);
                            $fwrite(logfd,"\n");
                        end
                        beat=0; eo=eo+1;
                    end else begin external[beat]=out_data; beat=beat+1; end
                end
                reads=0;writes=0;
                for(j=0;j<18;j=j+1) if(bank_ce[j]) begin
                    if(bank_we[j]) begin
                        writes=writes+1;
                        if(j%3==0) qw=qw+1; else uw=uw+1;
                    end else begin
                        reads=reads+1;
                        if(j%3==0) qr=qr+1; else ur=ur+1;
                    end
                end
                if(dut.meta.ce_in) begin
                    if(dut.meta.we_in) begin mw=mw+1; writes=writes+1; end
                    else begin mr=mr+1; reads=reads+1; end
                end
                if(reads>max_r) max_r=reads;
                if(writes>max_w) max_w=writes;
                if(dut.end_load) begin_core=ticks+1;
                if(dut.launch) begin
                    slots=slots+1; rq=0; ru=0; wu=0; meta=dut.pair;
                end
                if(dut.take_q) begin
                    if(dut.inject && dut.query!==(trial ? qs[32*dut.slot+rq] : 64'd0))
                        $fatal(1,"incorrect reinjected Q base=%0d row=%0d beat=%0d",dut.base,dut.slot,rq);
                    rq=rq+1;
                end
                if(dut.take_uv) begin prior[ru]=dut.prior; ru=ru+1; end
                if(dut.send_u) begin outputs[wu]=dut.u_out; wu=wu+1; end
                if(dut.commit) begin
                    if(rq!=32 || ru!=32 || wu!=32) $fatal(1,"transaction count");
                    if(trial && dut.replay) begin
                        $fwrite(logfd,"I %0d %0d %h %h",dut.base,dut.slot,meta[63:32],meta[31:0]);
                        for(j=0;j<32;j=j+1) $fwrite(logfd," %h",prior[j]);
                        $fwrite(logfd,"\n");
                    end
                    if(trial && dut.live) begin
                        states=states+1;
                        $fwrite(logfd,"R %0d %0d %h %h",dut.retire_base,dut.retired,dut.m_out,dut.l_out);
                        for(j=0;j<32;j=j+1) $fwrite(logfd," %h",outputs[j]);
                        $fwrite(logfd,"\n");
                    end
                    if(trial && !REFILL && dut.slot==n) begin
                        $fwrite(logfd,"T %0d %0d %0d\n",dut.base,begin_core-pass_start,ticks+1-begin_core);
                        pass_start=ticks+1;
                    end
                end
                if(!trial && n==8 && dut.base==2 && dut.uw && dut.wu==5) abort=1;
                @(negedge clk);
            end
            kv_valid=0;q_valid=0;out_ready=0;
            if(!trial && n==7) begin
                if(abort || !done) $fatal(1,"failed back-to-back warmup");
            end else if(!trial) begin
                if(!abort || done) $fatal(1,"missing abort");
                reset=1; @(posedge clk);
                if(out_valid || kv_ready || q_ready || start_ready) $fatal(1,"reset");
                @(negedge clk); reset=0;
            end else begin
                if(iq!=32*n || ik!=32*n || eo!=n || beat!=0) $fatal(1,"command accounting");
                $fwrite(logfd,"C %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d\n",
                  ticks-origin,slots,states,qr,qw,ur,uw,mr,mw,max_r,max_w,kr_wait,q_wait,out_wait);
            end
        end
        $fclose(logfd); $display("PASS n=%0d stalls=%0d",n,stalls); $finish;
    end
endmodule
