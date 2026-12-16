`timescale 1ns/1ps
module tb_compact_dual #(parameter W=4,H=1,C=4,N=4*C,F=W);
    localparam B=128/W,L=128/F,II=15+3*B+W,R=F/W;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [15:0] n_tokens=0;
    reg [16*F-1:0] k_in,v_in;
    reg [16*W*H-1:0] q_in;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index,q_index;
    wire [32*H-1:0] out_m,out_l;
    wire [128*H-1:0] out_u;
    compact_dual16 #(.W(W),.H(H),.C(C),.N(N),.F(F)) dut(.*);
    always #3 clk=!clk;
    reg [16*F-1:0] keys[0:N*L-1],vals[0:N*L-1];
    reg [16*W*H-1:0] queries[0:N*B-1];
    reg [31:0] rng=32'h12608a3b;
    reg held,keep_kv,keep_q;
    reg [192*H+17:0] saved;
    wire [192*H+17:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    integer fd,logfd,job,jobs,n,stalls,abort_at,i,j,ticks=0,origin,elapsed;
    integer ik,iq,row,beat,slot,active,ks,qs,os,accepted,finished,launched;
    integer key,slice,index,k_count,v_count,common,delay,outside,qrow,orow,mixed;
    integer next[0:1],k_beats[0:1],v_beats[0:1],read_count,g,s,base;
    always @(posedge clk) begin
        ticks<=ticks+1;
        if(ticks>55000)
            $fatal(1,"timeout job=%0d iq=%0d ik=%0d row=%0d A=%0d B=%0d pending=%b released=%b",
                    job, iq, ik, row, dut.slot[0], dut.slot[1], dut.pending, dut.released);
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
            next[0]=0; next[1]=0; read_count=0;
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
                qrow=(iq/B)^((iq/B)>=8 ? 2 : 0);
                orow=row<8 ? row : row<12 ? row^2 : 12+2*(1-row%2)+(row/2)%2;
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
                    if(q_valid) iq=iq+1;
                    else begin qs=qs+1; if(iq<C*B) outside=outside+1; end
                end
                if(mode==1 && kv_ready && kv_valid && q_ready && q_valid) $fatal(1,"shared bus oversubscription");
                for(g=0;g<2;g=g+1) begin
                    s=dut.slot[g];
                    base=g==0 ? (s>=20 ? 20 : s>=8 ? 8 : s>=2 ? 2 : 0) :
                                (s>=22 ? 22 : s>=12 ? 12 : s>=4 ? 4 : 0);
                    key=s-base;
                    if(dut.launch[g]) begin
                        if(s!==next[g] || dut.key[g]!==key) $fatal(1,"group slot mismatch");
                        if(dut.active[g*2+1]!==1 || dut.first[g*2+1]!==(key==0))
                            $fatal(1,"group schedule mismatch");
                        active=active+1+dut.active[g*2];
                        k_beats[g]=0; v_beats[g]=0;
                    end
                    if(dut.read_k[g]) read_count=read_count+1;
                    if(dut.read_v[g]) read_count=read_count+1;
                    if(dut.take_q[g]) begin
                        if(dut.k[g]!==keys[key*L+k_beats[g]]) $fatal(1,"K mismatch");
                        k_beats[g]=k_beats[g]+1;
                    end
                    if(dut.take_uv[g]) begin
                        if(dut.v[g]!==vals[key*L+v_beats[g]]) $fatal(1,"V mismatch");
                        v_beats[g]=v_beats[g]+1;
                    end
                    if(dut.finished[g]) begin
                        if(k_beats[g]!=B || v_beats[g]!=B) $fatal(1,"beats");
                        next[g]=next[g]+1;
                    end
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
                        if(beat==32) begin
                            $fwrite(logfd,"\n"); beat=0; row=row+1;
                        end else beat=beat+1;
                    end else begin os=os+1; if(row>=3*C) outside=outside+1; end
                end
                if((abort_at==1 && ik==1) || (abort_at==2 && next[0]==8 && dut.take_uv[0] && v_beats[0]>=5) ||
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
                if(active!==136 || next[0]!=36 || next[1]!=36 || read_count!=72*64)
                    $fatal(1,"key accounting");
                $fwrite(logfd,"T %0d %0d %0d %0d %0d %0d\n",elapsed,active,read_count,ks,qs,os);
            end
        end
        $fclose(fd); $fclose(logfd); $display("PASS %0d commands",jobs); $finish;
    end
endmodule
module tb_asic #(parameter C=4,H=1);
    tb_compact_dual #(.C(C),.H(H)) test();
    initial if($test$plusargs("DUMP")) begin
        $dumpfile("dual16.vcd");
        $dumpvars(0,test.dut.clk,test.dut.reset,test.dut.start_valid,test.dut.n_tokens,
                  test.dut.kv_valid,test.dut.k_in,test.dut.v_in,test.dut.q_valid,test.dut.q_in,
                  test.dut.out_ready);
    end
endmodule
