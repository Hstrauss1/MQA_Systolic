`timescale 1ns/1ps
module tb_compact #(parameter W=4,H=1,C=4,N=4*C,F=W);
    localparam B=128/W,L=128/F,II=15+3*B+W,R=F/W;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] n_tokens=0;
    reg [16*F-1:0] k_in,v_in;
    reg [16*W*H-1:0] q_in;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index,q_index;
    wire [32*H-1:0] out_m,out_l;
    wire [128*H-1:0] out_u;
    cached_compact #(.W(W),.H(H),.C(C),.N(N),.F(F)) dut(.*);
    always #3 clk=!clk;
    reg [16*F-1:0] keys[0:N*L-1],vals[0:N*L-1];
    reg [16*W*H-1:0] queries[0:N*B-1];
    reg [31:0] rng=32'h12608a3b;
    reg held,keep_kv,keep_q;
    reg [192*H+17:0] saved;
    wire [192*H+17:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    wire [C-1:0] enabled,first;
    genvar c;
    generate for(c=0;c<C;c=c+1) begin : monitoring
        assign enabled[c]=dut.column[c].active;
        assign first[c]=dut.column[c].first;
    end endgenerate
    integer fd,logfd,job,jobs,n,stalls,abort_at,i,j,ticks=0,origin,elapsed;
    integer ik,iq,row,beat,slot,active,ks,qs,os,accepted,finished,launched;
    integer key,slice,index,k_count,v_count,common,delay,outside,qrow,orow,mixed;
    wire [C-2:0] live,right;
    wire [2*C-3:0] relay_ce,relay_we;
    genvar b,m;
    generate for(b=0;b<C-1;b=b+1) begin : occupancy
        assign live[b]=dut.link[b].read;
        assign right[b]=dut.link[b].read_right;
        for(m=0;m<2;m=m+1) begin : banks
            assign relay_ce[2*b+m]=dut.link[b].storage.stripe[m].bank[0].mem.ce_in;
            assign relay_we[2*b+m]=dut.link[b].storage.stripe[m].bank[0].mem.we_in;
        end
    end endgenerate
    integer reads,writes,peak,occupancy_now,token_reads;
    integer next_key[0:C-1],current[0:C-1],phase[0:C-1];
    function integer tag(input integer j, input integer wave);
        case(wave)
            0: tag=j;
            1: tag=3*C-2-2*j;
            2: tag=C+1+2*j;
            3: tag=N-1-j;
            default: tag=-1;
        endcase
    endfunction
    always @(posedge clk) begin
        ticks<=ticks+1;
        if(ticks>5000000) $fatal(1,"timeout");
    end
    integer mode,slot_hold,uv_hold,q_pause;
    initial begin
        if(!$value$plusargs("MODE=%d",mode)) mode=0;
        fd=$fopen("cached.in","r"); logfd=$fopen("cached.out","w");
        if(!fd || !logfd || $fscanf(fd,"%d",jobs)!=1) $fatal(1,"input header");
        repeat(2) @(negedge clk);
        reset=0; start_valid=1; n_tokens=N-1;
        @(posedge clk); if(start_ready!==0) $fatal(1,"accepted short prompt");
        @(negedge clk); start_valid=0;
        for(job=0;job<jobs;job=job+1) begin
            if($fscanf(fd,"%d %d %d",n,stalls,abort_at)!=3 || n!=N) $fatal(1,"invalid run");
            for(i=0;i<n*L;i=i+1)
                if($fscanf(fd,"%h %h",keys[i],vals[i])!=2) $fatal(1,"short KV");
            for(i=0;i<n*B;i=i+1)
                if($fscanf(fd,"%h",queries[i])!=1) $fatal(1,"short Q");
            n_tokens=n; start_valid=1;
            @(posedge clk); if(start_ready!==1 || out_valid!==0) $fatal(1,"bad start");
            @(negedge clk);
            start_valid=0; n_tokens='x;
            reads=0;writes=0;peak=0;token_reads=0;
            for(j=0;j<C;j=j+1) begin
                next_key[j]=0; current[j]=j; phase[j]=0;
            end
            origin=ticks; ik=0; iq=0; row=0; beat=0; slot=0; active=0;
            ks=0; qs=0; os=0; accepted=0; finished=0;
            held=0; keep_kv=0; keep_q=0; outside=0; delay=0; mixed=0;
            common=stalls==2 ? II+9 : 0;
            q_pause=stalls==2 ? II+5 : 0;
            slot_hold=0; uv_hold=0;
            $fwrite(logfd,"BEGIN %0d\n",job);
            while(!done && !finished) begin
                rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
                kv_valid=keep_kv || (ik<n*L && (!stalls || rng[2:1]!=0));
                q_valid=keep_q || (iq<n*B && (!stalls || rng[4:3]!=0));
                out_ready=!stalls || rng[8:6]>=3;
                if(stalls && !held && (out_meta || out_last)) out_ready=0;
                if(common>0 && row==C+1 && out_valid) begin common=common-1; out_ready=0; end
                if(abort_at==3 && out_valid && beat==8) out_ready=0;
                // Mode 0 uses independent input links. Mode 1 arbitrates
                // a single channel, prefilling token 0 before Q. Mode 2
                // waits for the entire KV fill. Mode 3 delays KV on purpose.
                if(mode==1) begin
                    kv_valid=ik<n*L && (ik<L || !q_ready);
                    q_valid=iq<n*B && ik>=L && q_ready;
                end
                if(mode==2 && ik<n*L) q_valid=0;
                if(mode==3 && !keep_kv) begin
                    if(ticks-origin<155 || (ik==64 && ticks-origin<460) ||
                       (ik==192 && ticks-origin<1250)) kv_valid=0;
                end
                if(q_pause>0 && q_ready && iq==2*C*B+4 && !keep_q) begin
                    q_pause=q_pause-1; q_valid=0;
                end
                k_in=kv_valid ? keys[ik] : 'x;
                v_in=kv_valid ? vals[ik] : 'x;
                qrow=tag((iq/B/C==2 ? C-1-(iq/B)%C : (iq/B)%C),iq/B/C);
                orow=tag((row/C==1 ? C-1-row%C : row%C),row/C);
                q_in=q_valid ? queries[qrow*B+iq%B] : 'x;
                @(posedge clk);
                if(start_ready!==0 || done!==0) $fatal(1,"early completion");
                if(held && (!out_valid || packet!==saved)) $fatal(1,"unstable output");
                saved=packet; held=out_valid && !out_ready;
                keep_kv=kv_valid && !kv_ready; keep_q=q_valid && !q_ready;
                if(kv_ready) begin
                    if(ik>=n*L) $fatal(1,"KV refill");
                    if(kv_valid) ik=ik+1; else ks=ks+1;
                end
                if(q_ready) begin
                    if(iq>=n*B || q_index!==qrow) $fatal(1,"bad Q phase");
                    if(iq>=C*B && (!dut.turnover || k_count!=B))
                        $fatal(1,"query loaded before last dot beat");
                    if(q_valid) iq=iq+1;
                    else begin qs=qs+1; if(iq<C*B) outside=outside+1; end
                end
                if(mode==1 && kv_ready && kv_valid && q_ready && q_valid) $fatal(1,"shared bus oversubscription");
                if(dut.phase==dut.WAIT_IO || dut.phase==dut.PRIME) delay=delay+1;
                for(j=0;j<2*C-2;j=j+1) if(relay_ce[j]) begin
                    if(relay_we[j]) writes=writes+1; else reads=reads+1;
                end
                if(dut.cache.kr || dut.cache.vr) begin
                    if(dut.cache.valid_a) token_reads=token_reads+1;
                    if(dut.cache.valid_b) token_reads=token_reads+1;
                end
                if(dut.launch) begin
                    if(dut.slot!==slot) $fatal(1,"slot mismatch");
                    k_count=0; v_count=0; slot_hold=0;
                    occupancy_now=0;
                    for(j=0;j<C-1;j=j+1) if(live[j]) occupancy_now=occupancy_now+1;
                    if(occupancy_now>peak) peak=occupancy_now;
                    if(!stalls && !abort_at)
                        $display("SLOT %0d %0d %0d %0d %0d",slot,live,right,
                                   dut.cache.valid_a ? dut.cache.index_a : -1,
                                   dut.cache.valid_b ? dut.cache.index_b : -1);
                    for(j=0;j<C;j=j+1) begin
                        if(next_key[j]>current[j]) begin
                            next_key[j]=0; phase[j]=phase[j]+1;
                            current[j]=tag(j,phase[j]);
                        end
                        if(enabled[j]!==1 || first[j]!==(next_key[j]==0) || current[j]<0)
                            $fatal(1,"bad schedule");
                        active=active+H;
                    end
                    if(dut.cache.valid_a && dut.cache.valid_b) mixed=mixed+1;
                    launched=ticks;
                end
                if(dut.take_q || dut.take_uv) begin
                    if(dut.take_q && dut.rq!==k_count || dut.take_uv && dut.ru!==v_count)
                        $fatal(1,"beat order");
                    for(j=0;j<C;j=j+1) if(enabled[j]) begin
                        key=next_key[j];
                        if(dut.take_q) begin
                            index=key*L+k_count/R;
                            slice=(k_count%R)*16*W;
                            if(dut.k[j]!==keys[index][slice+:16*W])
                                $fatal(1,"K mismatch t=%0d c=%0d i=%0d",slot,j,k_count);
                        end else begin
                            index=key*L+v_count/R;
                            slice=(v_count%R)*16*W;
                            if(dut.v[j]!==vals[index][slice+:16*W])
                                $fatal(1,"V mismatch t=%0d c=%0d i=%0d",slot,j,v_count);
                        end
                    end
                    if(dut.take_q) k_count=k_count+1;
                    if(dut.take_uv) v_count=v_count+1;
                end
                if(dut.column[0].head[0].pe.raw_uv && !dut.allow_uv) begin
                    slot_hold=slot_hold+1; uv_hold=uv_hold+1;
                    if(dut.take_uv) $fatal(1,"early UV");
                end
                if(dut.key_done) begin
                    if(ticks-launched+1!=II+slot_hold || k_count!=B || v_count!=B) $fatal(1,"wrong II");
                    for(j=0;j<C;j=j+1) next_key[j]=next_key[j]+1;
                    slot=slot+1;
                end
                if(out_valid) begin
                    if(out_index!==orow || out_meta!==(beat==0) || out_last!==(beat==32))
                        $fatal(1,"output order");
                    if((row>=3*C && slot!=8*C+2) || ^packet===1'bx)
                        $fatal(1,"invalid output");
                    if(out_ready) begin
                        if(beat==0) $fwrite(logfd,"R %0d %h %h",orow,out_m,out_l);
                        else $fwrite(logfd," %h",out_u);
                        accepted=accepted+1;
                        if(beat==32) begin
                            $fwrite(logfd,"\n"); beat=0; row=row+1;
                        end else beat=beat+1;
                    end else begin os=os+1; if(row>=3*C) outside=outside+1; end
                end
                if((abort_at==1 && ik==1) || (abort_at==2 && slot==3*C && dut.take_uv && v_count>=5) ||
                   (abort_at==3 && held && beat==8)) finished=1;
                @(negedge clk);
            end
            kv_valid=0; q_valid=0; out_ready=0;
            elapsed=ticks-origin;
            if(abort_at) begin
                if(!finished || done) $fatal(1,"missing abort");
                reset=1; @(posedge clk);
                if(out_valid || kv_ready || q_ready || start_ready) $fatal(1,"reset response");
                @(negedge clk); reset=0;
                $fwrite(logfd,"\nABORT %0d\n",abort_at);
            end else begin
                if(!done || ik!=n*L || iq!=n*B || row!=n || accepted!=n*33) $fatal(1,"count mismatch");
                if(active!=H*n*(n+1)/2 || slot!=8*C+2 || mixed!=3*(C-1)) $fatal(1,"key accounting");
                if(elapsed!=C*B+C*33+slot*II+outside+delay+uv_hold)
                    $fatal(1,"unpriced cycles %0d",elapsed);
                $display("COUNT %0d %0d %0d %0d",peak,reads,writes,token_reads);
                $fwrite(logfd,"T %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d\n",
                          elapsed,ik,slot,mixed,ks,qs,os,outside,delay,active,uv_hold);
            end
        end
        $fclose(fd); $fclose(logfd); $display("PASS %0d commands",jobs); $finish;
    end
endmodule
module tb_asic #(parameter C=4,H=1);
    tb_compact #(.C(C),.H(H)) test();
    initial if($test$plusargs("DUMP")) begin
        $dumpfile("compact.vcd");
        $dumpvars(0,test.dut.clk,test.dut.reset,test.dut.start_valid,test.dut.n_tokens,
                  test.dut.kv_valid,test.dut.k_in,test.dut.v_in,test.dut.q_valid,test.dut.q_in,
                  test.dut.out_ready);
    end
endmodule
