`timescale 1ns/1ps
module tb_cached_dual;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] n_tokens=0;
    reg [63:0] k_in,v_in,q_in;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index,q_index;
    wire [31:0] out_m,out_l;
    wire [127:0] out_u;
`ifdef DUAL_FUSED
    dual_fused dut(.*);
    wire [1:0] waiting_uv;
    assign waiting_uv[0]=dut.column[1].pe.raw_uv && !dut.column[1].allow_uv;
    assign waiting_uv[1]=dut.column[3].pe.raw_uv && !dut.column[3].allow_uv;
`else
    cached_dual dut(.*);
    wire [1:0] waiting_uv=0;
`endif
    always #3 clk=!clk;
    initial if($test$plusargs("TRACE")) begin
        $dumpfile("dual.vcd");
        $dumpvars(0,dut.clk,dut.reset,dut.start_valid,dut.n_tokens,dut.kv_valid,
            dut.k_in,dut.v_in,dut.q_valid,dut.q_in,dut.out_ready);
    end
    reg [63:0] keys[0:255],vals[0:255],queries[0:255];
    reg [31:0] rng=32'h12608a3b;
    reg held,keep_kv,keep_q;
    reg [209:0] saved;
    wire [209:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    integer fd,logfd,job,jobs,n,stalls,abort_at,i,j,elapsed;
    integer ik,iq,row,beat,active,ks,qs,os,finished,loads,shared,parallel,both,burst;
    integer s[0:1],launched[0:1],kc[0:1],vc[0:1],token[0:1];
    integer qrow[0:7],orow[0:7],g,col,headrow;
    integer serial,lf,shared16,urgent,blocked[0:1],uv_wait;
    genvar b;
    generate for(b=0;b<8;b=b+1) begin: checks
        always @(posedge clk) if(!reset && dut.busy) begin
            if((0+dut.token[b].wr+dut.token[b].ka+dut.token[b].kb)>1 ||
               (0+dut.token[b].wr+dut.token[b].va+dut.token[b].vb)>1)
                $fatal(1,"1RW collision on token %0d",b);
        end
    end endgenerate
    initial begin
        qrow[0]=0;qrow[1]=1;qrow[2]=2;qrow[3]=3;qrow[4]=6;qrow[5]=7;qrow[6]=4;qrow[7]=5;
        orow[0]=0;orow[1]=1;orow[2]=2;orow[3]=3;orow[4]=6;orow[5]=4;orow[6]=7;orow[7]=5;
        serial=$test$plusargs("SERIAL");
        shared16=$test$plusargs("SHARED16");
        urgent=$test$plusargs("PRIORITY");
        fd=$fopen("cached.in","r"); logfd=$fopen("cached.out","w"); lf=$fopen("launch.out","w");
        if(!fd || !logfd || $fscanf(fd,"%d",jobs)!=1) $fatal(1,"input header");
        repeat(2) @(negedge clk);
        reset=0; start_valid=1; n_tokens=7;
        @(posedge clk); if(start_ready!==0) $fatal(1,"accepted short prompt");
        @(negedge clk); start_valid=0;
        for(job=0;job<jobs;job=job+1) begin
            if($fscanf(fd,"%d %d %d",n,stalls,abort_at)!=3 || n!=8) $fatal(1,"invalid run");
            for(i=0;i<256;i=i+1)
                if($fscanf(fd,"%h %h",keys[i],vals[i])!=2) $fatal(1,"short KV");
            for(i=0;i<256;i=i+1)
                if($fscanf(fd,"%h",queries[i])!=1) $fatal(1,"short Q");
            n_tokens=n; start_valid=1;
            @(posedge clk); if(start_ready!==1 || out_valid!==0) $fatal(1,"bad start");
            @(negedge clk); start_valid=0; n_tokens='x;
            ik=0; iq=0; row=0; beat=0; active=0; elapsed=0;
            ks=0; qs=0; os=0; finished=0; held=0; keep_kv=0; keep_q=0;
            loads=0; shared=0; parallel=0; both=0; burst=(stalls==2 ? 301 : 0); uv_wait=0;
            for(g=0;g<2;g=g+1) begin s[g]=0; launched[g]=-1; kc[g]=0; vc[g]=0; end
            $fwrite(logfd,"BEGIN %0d\n",job);
            while(!done && !finished) begin
                if(elapsed>50000) $fatal(1,"timeout job=%0d",job);
                rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
                kv_valid=keep_kv || (ik<256 && (!stalls || rng[2:1]!=0));
                q_valid=keep_q || (iq<256 && (!serial || ik==256) && (!stalls || rng[4:3]!=0));
                if(stalls==3 && ik==32 && elapsed<500) kv_valid=0;
                if(stalls==4 && iq==64 && elapsed<500) q_valid=0;
                if(shared16) begin
                    kv_valid=ik<256 && (ik<32 || !q_ready);
                    q_valid=iq<256 && ik>=32 && q_ready;
                    if(urgent && iq==128 && ik<64) begin
                        kv_valid=1; q_valid=0;
                    end
                end
                out_ready=!stalls || rng[8:6]>=3;
                if(stalls && !held && (out_meta || out_last)) out_ready=0;
                if(burst>0 && row==1 && out_valid) begin burst=burst-1; out_ready=0; end
                if(abort_at==3 && out_valid && beat==8) out_ready=0;
                k_in=kv_valid ? keys[ik] : 'x;
                v_in=kv_valid ? vals[ik] : 'x;
                if(iq<256 && q_index!==qrow[iq/32]) $fatal(1,"Q reorder");
                q_in=q_valid ? queries[q_index*32+iq%32] : 'x;
                @(posedge clk);
                if(start_ready!==0 || done!==0) $fatal(1,"early completion");
                if(held && (!out_valid || packet!==saved)) $fatal(1,"unstable output");
                saved=packet; held=out_valid && !out_ready;
                keep_kv=kv_valid && !kv_ready; keep_q=q_valid && !q_ready;
                if(dut.write && dut.load_q) loads=loads+1;
                if(kv_ready) begin
                    if(ik>=256) $fatal(1,"KV refill");
                    if(kv_valid) ik=ik+1; else ks=ks+1;
                end
                if(q_ready) begin
                    if(iq>=256 || q_index!==qrow[iq/32]) $fatal(1,"Q overflow");
                    if(q_valid) iq=iq+1; else if(!serial || (ik==256 && !dut.write)) qs=qs+1;
                end
                if(&(dut.working | dut.launch)) parallel=parallel+1;
                if(&(dut.take_q | dut.take_uv)) shared=shared+1;
                if((&dut.read_k) || (&dut.read_v)) both=both+1;
                for(g=0;g<2;g=g+1) begin
                    if(dut.launch[g]) begin
                        if(dut.slot[g]!==s[g] || s[g]>=10) $fatal(1,"slot mismatch");
                        token[g]=s[g]<(2+g*2) ? s[g] : s[g]-(2+g*2);
                        if(dut.key[g]!==token[g] || (token[g]+1)*32>ik) $fatal(1,"key not resident");
                        for(j=0;j<2;j=j+1) begin
                            col=2*g+j;
                            headrow=s[g]<(2+g*2) ? col : 6-g*2+j;
                            if(dut.active[col] !== (headrow>=token[g]) ||
                               dut.first[col] !== (token[g]==0)) $fatal(1,"mask or initial state");
                            if(dut.active[col]) active=active+1;
                        end
                        kc[g]=0; vc[g]=0; launched[g]=elapsed; blocked[g]=0;
                        $fwrite(lf,"%0d %0d %0d %0d %0d\n",job,g,s[g],token[g],elapsed);
                    end
                    if(dut.working[g]) for(j=0;j<2;j=j+1) begin
                        col=2*g+j;
                        if(dut.qk[col] !== (dut.active[col] && dut.take_q[g]) ||
                           dut.uv[col] !== (dut.active[col] && dut.take_uv[g]) ||
                           dut.done_pe[col] !== (dut.active[col] && dut.finished[g]))
                           $fatal(1,"group divergence");
                    end
                    if(waiting_uv[g]) begin
                        if(s[g]!=2+2*g || vc[g]!=0) $fatal(1,"unexpected UV stall");
                        blocked[g]=blocked[g]+1;
                        uv_wait=uv_wait+1;
                    end
                    if(dut.take_q[g]) begin
                        if(dut.rq[g]!==kc[g] || dut.k[g]!==keys[32*token[g]+kc[g]])
                            $fatal(1,"wrong K %0d/%0d/%0d",g,s[g],kc[g]);
                        kc[g]=kc[g]+1;
                    end
                    if(dut.take_uv[g]) begin
                        if(dut.ru[g]!==vc[g] || dut.v[g]!==vals[32*token[g]+vc[g]])
                            $fatal(1,"wrong V %0d/%0d/%0d",g,s[g],vc[g]);
                        vc[g]=vc[g]+1;
                    end
                    if(dut.finished[g]) begin
                        if(elapsed-launched[g]+1!=115+blocked[g] || kc[g]!=32 || vc[g]!=32)
                            $fatal(1,"beat count");
                        s[g]=s[g]+1;
                    end
                end
                if(out_valid) begin
                    if(out_index!==orow[row] || out_meta!==(beat==0) || out_last!==(beat==32) ||
                       ^packet===1'bx) $fatal(1,"bad output row %0d beat %0d",row,beat);
                    if(out_ready) begin
                        if(beat==0) $fwrite(logfd,"R %0d %h %h",out_index,out_m,out_l);
                        else $fwrite(logfd," %h",out_u);
                        if(beat==32) begin
                            $fwrite(logfd,"\n"); beat=0; row=row+1;
                        end else beat=beat+1;
                    end else os=os+1;
                end
                if((abort_at==1 && ik==1) || (abort_at==2 && s[0]==5 && vc[0]>=5) ||
                   (abort_at==3 && held && beat==8)) finished=1;
                elapsed=elapsed+1;
                @(negedge clk);
            end
            kv_valid=0; q_valid=0; out_ready=0;
            if(abort_at) begin
                if(!finished || done) $fatal(1,"missing abort");
                reset=1; @(posedge clk);
                if(out_valid || kv_ready || q_ready || start_ready) $fatal(1,"reset response");
                @(negedge clk); reset=0;
                $fwrite(logfd,"\nABORT %0d\n",abort_at);
            end else begin
                if(!done || ik!=256 || iq!=256 || row!=8 || beat!=0 ||
                   active!=36 || s[0]!=10 || s[1]!=10) $fatal(1,"counts");
                $fwrite(logfd,"T %0d %0d %0d %0d %0d %0d %0d %0d %0d\n",
                    elapsed,ks,qs,os,loads,parallel,shared,both,uv_wait);
            end
        end
        $fclose(fd); $fclose(logfd); $fclose(lf); $display("PASS %0d commands",jobs); $finish;
    end
endmodule
