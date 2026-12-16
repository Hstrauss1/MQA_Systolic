`timescale 1ns/1ps
module tb_cached_many #(parameter W=4,H=1,C=4,N=4*C,F=W);
    localparam B=128/W,L=128/F,II=15+3*B+W,R=F/W;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] n_tokens=0;
    reg [16*F-1:0] k_in,v_in;
    reg [16*W*H-1:0] q_in;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index,q_index;
    wire [32*H-1:0] out_m,out_l;
    wire [128*H-1:0] out_u;
    wire [16*W-1:0] k[0:C-1],v[0:C-1];
    wire [$clog2(B)-1:0] rq,ru;
`ifdef ROLL_MANY
    cached_many_roll #(.W(W),.H(H),.C(C),.N(N),.F(F)) dut(.*);
    assign rq=dut.broadcast.rq;
    assign ru=dut.broadcast.ru;
`else
    cached_many #(.W(W),.H(H),.C(C),.N(N),.F(F)) dut(.*);
    assign rq=dut.rq;
    assign ru=dut.ru;
`endif
    always #2.5 clk=!clk;
    reg [16*F-1:0] keys[0:N*L-1],vals[0:N*L-1];
    reg [16*W*H-1:0] queries[0:N*B-1];
    reg [31:0] rng=32'h12608a3b;
    reg held,keep_kv,keep_q;
    reg [192*H+17:0] saved;
    wire [192*H+17:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    wire [C-1:0] enabled,first;
    genvar c;
    generate for(c=0;c<C;c=c+1) begin : monitoring
`ifdef ROLL_MANY
        assign k[c]=dut.k;
        assign v[c]=dut.v;
`else
        assign k[c]=dut.k[c];
        assign v[c]=dut.v[c];
`endif
        assign enabled[c]=dut.column[c].active;
        assign first[c]=dut.column[c].first;
    end endgenerate
    integer fd,logfd,job,jobs,n,stalls,abort_at,i,j,ticks=0,origin,elapsed;
    integer ik,iq,row,beat,slot,active,ks,qs,os,accepted,finished,launched;
    integer key,slice,index,k_count,v_count,common,delay,outside,qrow,orow,mixed;
    integer pf,slots,next_desc,base,sz,pair_no,ordinal,addr_prefix,addr_wave,staged,primes;
    integer preloads,finals,masked_slots;
    integer qo[0:N-1],oo[0:N-1],ref_key[0:C-1];
    task descriptor;
        begin
            if($fscanf(pf,"%d%d%d%d%d%d",base,sz,pair_no,ordinal,addr_prefix,addr_wave)!=6)
                $fatal(1,"bad descriptor");
            for(j=0;j<C;j=j+1) if($fscanf(pf,"%d",ref_key[j])!=1) $fatal(1,"bad key");
        end
    endtask
    always @(posedge clk) begin
        ticks<=ticks+1;
        if(ticks>5000000) $fatal(1,"timeout");
    end
    initial begin
        fd=$fopen("cached.in","r"); pf=$fopen("plan.in","r"); logfd=$fopen("cached.out","w");
        if(!fd || !logfd || $fscanf(fd,"%d",jobs)!=1) $fatal(1,"input header");
        repeat(2) @(negedge clk);
        reset=0; start_valid=1; n_tokens=N+1;
        @(posedge clk); if(start_ready!==0) $fatal(1,"accepted oversized prompt");
        @(negedge clk); start_valid=0;
        for(job=0;job<jobs;job=job+1) begin
            if($fscanf(fd,"%d %d %d",n,stalls,abort_at)!=3 || n<1 || n>N) $fatal(1,"invalid run");
            for(i=0;i<n*L;i=i+1)
                if($fscanf(fd,"%h %h",keys[i],vals[i])!=2) $fatal(1,"short KV");
            for(i=0;i<n*B;i=i+1)
                if($fscanf(fd,"%h",queries[i])!=1) $fatal(1,"short Q");
            if($fscanf(pf,"%d",slots)!=1) $fatal(1,"missing plan");
            for(i=0;i<n;i=i+1)
                if($fscanf(pf,"%d%d",qo[i],oo[i])!=2) $fatal(1,"order");
            n_tokens=n; start_valid=1;
            @(posedge clk); if(start_ready!==1 || out_valid!==0) $fatal(1,"bad start");
            @(negedge clk);
            start_valid=0; n_tokens='x;
            origin=ticks; ik=0; iq=0; row=0; beat=0; slot=0; active=0;
            ks=0; qs=0; os=0; accepted=0; finished=0;
            held=0; keep_kv=0; keep_q=0; outside=0; delay=0; mixed=0;
            next_desc=0; preloads=0; finals=0; masked_slots=0; staged=0; primes=0;
            common=stalls==2 ? II+9 : 0;
            $fwrite(logfd,"BEGIN %0d\n",job);
            while(!done && !finished) begin
                rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
                kv_valid=keep_kv || (ik<n*L && (!stalls || rng[2:1]!=0));
                q_valid=keep_q || (iq<n*B && (!stalls || rng[4:3]!=0));
                out_ready=!stalls || rng[8:6]>=3;
                if(stalls && !held && (out_meta || out_last)) out_ready=0;
                if(common>0 && row==n-2*C && out_valid) begin common=common-1; out_ready=0; end
                if(abort_at==3 && out_valid && beat==8) out_ready=0;
                k_in=kv_valid ? keys[ik] : 'x;
                v_in=kv_valid ? vals[ik] : 'x;
                qrow=qo[iq/B];
                orow=oo[row];
                q_in=q_valid ? queries[qrow*B+iq%B] : 'x;
                @(posedge clk);
                if(start_ready!==0 || done!==0) $fatal(1,"early completion");
                if(held && (!out_valid || packet!==saved)) $fatal(1,"unstable output");
                saved=packet; held=out_valid && !out_ready;
                keep_kv=kv_valid && !kv_ready; keep_q=q_valid && !q_ready;
                if(kv_ready) begin
                    if(ik>=n*L || iq!=0) $fatal(1,"KV refill");
                    if(kv_valid) ik=ik+1; else ks=ks+1;
                end
                if(q_ready) begin
                    if(ik!=n*L || iq>=n*B || q_index!==qrow) $fatal(1,"bad Q phase");
                    if(q_valid) begin
                        iq=iq+1;
                        if(dut.phase==dut.INITIAL_Q || dut.phase==dut.FINAL) preloads=preloads+1;
                    end else begin qs=qs+1; if(dut.phase==dut.INITIAL_Q || dut.phase==dut.FINAL) outside=outside+1; end
                end
                if(dut.phase==dut.WAIT_IO) delay=delay+1;
                if(dut.phase==dut.PRIME) primes=primes+1;
                if(dut.launch) begin
                    descriptor(); next_desc=next_desc+1;
                    if(dut.base!==base || dut.slot!==ordinal || dut.size!==sz )
                        $fatal(1,"group mismatch");
`ifndef ROLL_MANY
                    if(dut.paired!==pair_no) $fatal(1,"group mode");
                    if(dut.prefix_valid!==(addr_prefix>=0) || dut.wave_valid!==(addr_wave>=0))
                        $fatal(1,"stream request mask");
                    if(addr_wave>=0 && dut.injected!==addr_wave) $fatal(1,"wave source key");
                    if(addr_prefix>=0 && addr_wave>=0 && addr_prefix%2==addr_wave%2)
                        $fatal(1,"bank conflict");
                    if(addr_wave>=0 && dut.staged) staged=staged+1;
                    if(dut.source[0].needed && dut.source[1].needed) mixed=mixed+1;
`endif
                    k_count=0; v_count=0;
                    for(j=0;j<C;j=j+1) begin
                        if(enabled[j] !== (ref_key[j]>=0) || (enabled[j] && first[j]!==(ref_key[j]==0)))
                            $fatal(1,"bad schedule");
                        if(enabled[j]) active=active+H;
                    end
                    if(enabled==0) masked_slots=masked_slots+1;
                    launched=ticks;
                end
                if(dut.take_q || dut.take_uv) begin
                    if(dut.take_q && rq!==k_count || dut.take_uv && ru!==v_count)
                        $fatal(1,"beat order");
                    for(j=0;j<C;j=j+1) if(enabled[j]) begin
                        key=ref_key[j];
                        if(dut.take_q) begin
                            index=key*L+k_count/R;
                            slice=(k_count%R)*16*W;
                            if(k[j]!==keys[index][slice+:16*W])
                                $fatal(1,"K mismatch t=%0d c=%0d i=%0d",slot,j,k_count);
                        end else begin
                            index=key*L+v_count/R;
                            slice=(v_count%R)*16*W;
                            if(v[j]!==vals[index][slice+:16*W])
                                $fatal(1,"V mismatch t=%0d c=%0d i=%0d",slot,j,v_count);
                        end
                    end
                    if(dut.take_q) k_count=k_count+1;
                    if(dut.take_uv) v_count=v_count+1;
                end
                if(dut.key_done) begin
                    if(ticks-launched+1!=II || k_count!=B || v_count!=B) $fatal(1,"wrong II");
                    slot=slot+1;
                end
                if(out_valid) begin
                    if(out_index!==orow || out_meta!==(beat==0) || out_last!==(beat==32))
                        $fatal(1,"output order");
                    if(^packet===1'bx)
                        $fatal(1,"invalid output");
                    if(out_ready) begin
                        if(beat==0) $fwrite(logfd,"R %0d %h %h",orow,out_m,out_l);
                        else $fwrite(logfd," %h",out_u);
                        accepted=accepted+1;
                        if(dut.phase==dut.FINAL) finals=finals+1;
                        if(beat==32) begin
                            $fwrite(logfd,"\n"); beat=0; row=row+1;
                        end else beat=beat+1;
                    end else begin os=os+1; if(dut.phase==dut.FINAL) outside=outside+1; end
                end
                if((abort_at==1 && ik==1) || (abort_at==2 && slot==slots-1 && dut.take_uv && v_count>=5) ||
                   (abort_at==3 && held && beat==8)) finished=1;
                @(negedge clk);
            end
            kv_valid=0; q_valid=0; out_ready=0;
            elapsed=ticks-origin;
            if(abort_at) begin
                if(!finished || done) $fatal(1,"missing abort");
                while(next_desc<slots) begin descriptor(); next_desc=next_desc+1; end
                reset=1; @(posedge clk);
                if(out_valid || kv_ready || q_ready || start_ready) $fatal(1,"reset response");
                @(negedge clk); reset=0;
                $fwrite(logfd,"\nABORT %0d\n",abort_at);
            end else begin
                if(!done || ik!=n*L || iq!=n*B || row!=n || accepted!=n*33) $fatal(1,"count mismatch");
                if(active!=H*n*(n+1)/2 || slot!=slots || next_desc!=slots) $fatal(1,"key accounting");
                if(elapsed!=ik+preloads+finals+slot*II+primes+ks+outside+delay)
                    $fatal(1,"unpriced cycles %0d",elapsed);
                $fwrite(logfd,"T %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d\n",
                          elapsed,ik,slot,mixed,ks,qs,os,outside,delay,active,preloads,finals,primes,staged,masked_slots);
            end
        end
        $fclose(fd); $fclose(pf); $fclose(logfd); $display("PASS %0d commands",jobs); $finish;
    end
endmodule
