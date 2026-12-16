`timescale 1ns/1ps
module tb_wide_turnover;
    reg clk=0,reset=1,key_valid=0,key_last=0,q_valid=0,out_ready=0;
    reg [127:0] q,k,v;
    wire key_ready,q_ready,take_k,take_v,out_valid,out_meta,out_last;
    wire [4:0] out_word;
    wire [31:0] out_m,out_l;
    wire [127:0] out_u;
    wide_turnover dut(.*);
    always #3 clk=!clk;
    reg [127:0] qq[0:255],kk[0:255],vv[0:255];
    integer lengths[0:15];
    integer fd,logfd,njobs,job,n,mode,abort_at,i,t,iq,ik,iv,ri,key;
    integer row,beat,launches,last_tick,waits,holds,overlap,expect_index,tstart;
    reg [31:0] rng=32'hdd97152f;
    reg [198:0] saved;
    wire [198:0] bus={out_meta,out_last,out_word,out_m,out_l,out_u};
    always @(posedge clk) if(!reset &&
        (0+dut.pe.state_bank[0].qr+dut.pe.state_bank[0].qw+dut.pe.state_bank[0].ur+
           dut.pe.state_bank[0].uw+dut.pe.state_bank[0].ex)>1)
        $display("job=%0d t=%0d launch=%0d qr=%b qw=%b ur=%b uw=%b ex=%b",job,t,last_tick,
            dut.pe.state_bank[0].qr,dut.pe.state_bank[0].qw,dut.pe.state_bank[0].ur,
            dut.pe.state_bank[0].uw,dut.pe.state_bank[0].ex);
    reg held,keep;
    initial begin
        fd=$fopen("wide.in","r");
        logfd=$fopen("wide.out","w");
        if(!fd || !logfd || $fscanf(fd,"%d",njobs)!=1) $fatal(1,"open");
        for(job=0;job<njobs;job=job+1) begin
            if($fscanf(fd,"%d %d %d",n,mode,abort_at)!=3 || n<1 || n>16) $fatal(1,"job");
            for(i=0;i<n;i=i+1)
                if($fscanf(fd,"%d",lengths[i])!=1 || lengths[i]<1 || lengths[i]>n) $fatal(1,"length");
            for(i=0;i<n*16;i=i+1)
                if($fscanf(fd,"%h %h %h",qq[i],kk[i],vv[i])!=3) $fatal(1,"vectors");
            reset=1; out_ready=0; q_valid=0; key_valid=0;
            repeat(2) @(negedge clk);
            if(out_valid || q_ready || key_ready) $fatal(1,"reset");
            reset=0; t=0; iq=0; ik=0; iv=0; ri=0; key=0; row=0; beat=0;
            holds=0; waits=0; launches=0; overlap=0; held=0; keep=0; last_tick=-1; tstart=0;
            $fdisplay(logfd,"BEGIN %0d",job);
            while(row<n && (!abort_at || t<abort_at)) begin
                if(t>50000) $fatal(1,"timeout");
                rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
                key_valid=ri<n && !dut.running;
                // Hold the next command until seven output beats have been
                // accepted. It must wait through the low-bank drain.
                if(mode==4 && row<ri && beat<7) key_valid=0;
                key_last=ri<n && key==lengths[ri]-1;
                q_valid=iq<n*16 && (keep || mode!=2 || rng[3:2]!=0);
                q=iq<n*16 ? qq[iq] : 'x;
                k=ik<16 && ri<n ? kk[key*16+ik] : 'x;
                v=iv<16 && ri<n ? vv[key*16+iv] : 'x;
                out_ready=mode==0 || rng[7:5]>=3;
                if(mode && out_valid && !held && (out_meta || out_last)) out_ready=0;
                if(mode==3 && out_valid && row==0 && holds<100) out_ready=0;
                @(posedge clk);
                if(held && (!out_valid || bus!==saved)) $fatal(1,"output moved under stall");
                if(out_valid && ^bus===1'bx) $fatal(1,"invalid output");
                held=out_valid && !out_ready; saved=bus;
                if(held) holds=holds+1;
                if(dut.pe.raw_uv && !dut.allow_uv) waits=waits+1;
                if(dut.pe.write_valid!==dut.value_pipe[2]) $fatal(1,"U write latency");
                if(dut.pe.u_write && out_valid) $fatal(1,"old U clobbered");
                keep=q_valid && !q_ready;
                if(q_valid && q_ready) begin
                    if(iq%16!==dut.loaded) $fatal(1,"Q order");
                    if(iq>=16 && dut.running) overlap=overlap+1;
                    if(!mode && iq>=16 && (!dut.running || !dut.last_hold))
                        $fatal(1,"missed Q preload");
                    if(!mode && iq>=16 && !dut.first_hold && t-last_tick!=18+iq%16)
                        $fatal(1,"ordinary Q refill phase");
                    iq=iq+1;
                end
                if(key_valid && key_ready) begin
                    if(iq<(ri+1)*16) $fatal(1,"early launch");
                    if(mode==4 && out_valid) $fatal(1,"unsafe late launch");
                    if(last_tick>=0 && (t-last_tick<71 || (!mode && t-last_tick!=71)))
                        $fatal(1,"II %0d",t-last_tick);
                    if(last_tick<0) tstart=t;
                    last_tick=t; launches=launches+1;
                end
                if(take_k) begin
                    if(t-last_tick!=1+ik || ik>=16) $fatal(1,"K phase");
                    ik=ik+1;
                end
                if(take_v) begin
                    if((!mode && t-last_tick!=36+2*iv) || iv>=16) $fatal(1,"V phase %0d",t-last_tick);
                    iv=iv+1;
                end
                if(dut.done) begin
                    if(ik!=16 || iv!=16 || (!mode && t-last_tick!=70)) $fatal(1,"completion");
                    ik=0; iv=0;
                    if(key_last) begin ri=ri+1; key=0; end
                    else key=key+1;
                end
                if(out_valid && out_ready) begin
                    if(out_meta!==(beat==0) || out_last!==(beat==32)) $fatal(1,"packet");
                    expect_index=beat<=16 ? 2*beat-1 : 2*(beat-17);
                    if(beat==0) $fdisplay(logfd,"H %0d %h %h",row,out_m,out_l);
                    else begin
                        if(out_word!==expect_index[4:0]) $fatal(1,"label");
                        $fdisplay(logfd,"U %0d %h",out_word,out_u);
                    end
                    if(beat==32) begin row=row+1; beat=0; end
                    else beat=beat+1;
                end
                t=t+1;
                @(negedge clk);
            end
            if(abort_at) $fdisplay(logfd,"ABORT %0d",t);
            else begin
                if(iq!=16*n || ri!=n || out_valid) $fatal(1,"incomplete");
                $fdisplay(logfd,"T %0d %0d %0d %0d %0d %0d",t,launches,holds,waits,overlap,tstart);
            end
        end
        $fclose(logfd); $display("PASS wide turnover"); $finish;
    end
endmodule
