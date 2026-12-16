`timescale 1ns/1ps
// The checker supplies a series of commands, including resets partway
// through a command. Commands re-use the same physical, uncleared SRAMs.
module tb_cached_array #(parameter W=4,H=2,C=3,N=11,F=64);
    localparam B=128/W,L=128/F,II=15+3*B+W,R=F/W;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] n_tokens=0;
    reg [16*F-1:0] k_in,v_in;
    reg [16*W*H-1:0] q_in;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index;
    wire [32*H-1:0] out_m,out_l;
    wire [128*H-1:0] out_u;
    cached_array #(.W(W),.H(H),.C(C),.N(N),.F(F)) dut(.*);
    always #2.5 clk=!clk;
    reg [16*F-1:0] keys[0:N*L-1],vals[0:N*L-1];
    reg [16*W*H-1:0] queries[0:N*B-1];
    reg [31:0] rng=32'h12608a3b;
    reg held,keep_kv,keep_q;
    reg [192*H+17:0] saved;
    wire [192*H+17:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    wire [C-1:0] enabled;
    genvar c;
    generate for(c=0;c<C;c=c+1) begin : monitoring
        assign enabled[c]=dut.column[c].active;
    end endgenerate
    integer fd,logfd,job,jobs,n,stalls,abort_at,i,j,ticks=0,origin,elapsed;
    integer ik,iq,row,beat,steps,primes,active,ks,qs,os,accepted,finished,launched;
    integer bcast_k,bcast_v,index,slice,stop,previous,first_tile;
    always @(posedge clk) begin
        ticks<=ticks+1;
        if(ticks>5000000) $fatal(1,"timeout");
    end
    task step;
        begin rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5); end
    endtask
    initial begin
        fd=$fopen("cached.in","r"); logfd=$fopen("cached.out","w");
        if(!fd || !logfd || $fscanf(fd,"%d",jobs)!=1) $fatal(1,"input header");
        repeat(2) @(negedge clk);
        reset=0; start_valid=1; n_tokens=0;
        @(posedge clk); if(start_ready!==0) $fatal(1,"accepted zero length");
        @(negedge clk); n_tokens=N+1;
        @(posedge clk); if(start_ready!==0) $fatal(1,"accepted overcapacity prompt");
        @(negedge clk); start_valid=0;
        for(job=0;job<jobs;job=job+1) begin
            if($fscanf(fd,"%d %d %d",n,stalls,abort_at)!=3 || n<1 || n>N)
                $fatal(1,"invalid run");
            for(i=0;i<n*L;i=i+1)
                if($fscanf(fd,"%h %h",keys[i],vals[i])!=2) $fatal(1,"short KV");
            for(i=0;i<n*B;i=i+1)
                if($fscanf(fd,"%h",queries[i])!=1) $fatal(1,"short Q");
            n_tokens=n; start_valid=1;
            @(posedge clk); if(start_ready!==1 || out_valid!==0) $fatal(1,"bad start");
            @(negedge clk);
            start_valid=0; n_tokens='x;
            origin=ticks; ik=0; iq=0; row=0; beat=0; steps=0; primes=0; active=0;
            ks=0; qs=0; os=0; accepted=0; finished=0;
            bcast_k=0; bcast_v=0; held=0; keep_kv=0; keep_q=0;
            first_tile=n%C==0 ? C : n%C;
            stop=first_tile; previous=0;
            $fwrite(logfd,"BEGIN %0d\n",job);
            while(!done && !finished) begin
                step();
                kv_valid=keep_kv || (ik<n*L && (!stalls || rng[2:1]!=0));
                q_valid=keep_q || (iq<n*B && (!stalls || rng[4:3]!=0));
                out_ready=!stalls || rng[8:6]>=3;
                if(stalls && !held && (out_meta || out_last)) out_ready=0;
                if(abort_at==3 && out_valid && beat==8) out_ready=0;
                k_in=kv_valid ? keys[ik] : 'x;
                v_in=kv_valid ? vals[ik] : 'x;
                q_in=q_valid ? queries[iq] : 'x;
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
                    if(ik!=n*L || iq>=n*B) $fatal(1,"bad Q phase");
                    if(q_valid) iq=iq+1; else qs=qs+1;
                end
                if(dut.prime && !dut.advance) primes=primes+1;
                if(dut.launch) begin
                    if(iq!=stop*B || dut.key!==previous)
                        $fatal(1,"incorrect key or tile");
                    for(j=0;j<C;j=j+1) begin
                        if(enabled[j]!==((row+j<stop) && (previous<=row+j)))
                            $fatal(1,"causal mask mismatch");
                        if(enabled[j]) active=active+H;
                    end
                    launched=ticks; steps=steps+1; previous=previous+1;
                end
                if(dut.take_q) begin
                    index=dut.key*L+dut.broadcast.rq/R;
                    slice=(dut.broadcast.rq%R)*16*W;
                    if(dut.k!==keys[index][slice+:16*W]) $fatal(1,"K broadcast mismatch");
                    bcast_k=bcast_k+1;
                end
                if(dut.take_uv) begin
                    index=dut.key*L+dut.broadcast.ru/R;
                    slice=(dut.broadcast.ru%R)*16*W;
                    if(dut.v!==vals[index][slice+:16*W]) $fatal(1,"V broadcast mismatch");
                    bcast_v=bcast_v+1;
                end
                if(dut.key_done && ticks-launched+1!=II) $fatal(1,"extra key clock");
                if(out_valid) begin
                    if(out_index!==row[15:0] || out_meta!==(beat==0) || out_last!==(beat==32))
                        $fatal(1,"output order");
                    if(previous!=stop || ^packet===1'bx) $fatal(1,"invalid output payload");
                    if(out_ready) begin
                        if(beat==0) $fwrite(logfd,"R %0d %h %h",row,out_m,out_l);
                        else $fwrite(logfd," %h",out_u);
                        accepted=accepted+1;
                        if(beat==32) begin
                            $fwrite(logfd,"\n"); beat=0; row=row+1;
                            if(row==stop) begin stop=stop+C; previous=0; end
                        end else beat=beat+1;
                    end else os=os+1;
                end
                if((abort_at==1 && ik==1) || (abort_at==2 && bcast_v>=5) ||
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
                if(active!=H*n*(n+1)/2 || bcast_k!=steps*B || bcast_v!=steps*B)
                    $fatal(1,"key accounting mismatch");
                if(steps!=((n+C-1)/C)*(n+first_tile)/2 || primes!=(n+C-1)/C)
                    $fatal(1,"unexpected tiling");
                if(elapsed!=ik+iq+accepted+steps*II+primes+ks+qs+os)
                    $fatal(1,"unpriced cycles %0d",elapsed);
                $fwrite(logfd,"T %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d\n",
                          elapsed,ik,iq,steps,primes,accepted,ks,qs,os,active);
            end
        end
        $fclose(fd); $fclose(logfd); $display("PASS %0d commands",jobs); $finish;
    end
endmodule
