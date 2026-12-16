module tb_score_wave #(parameter EARLY=1, STREAM=1);
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [31:0] k_in,v_in,q_in;
    wire start_ready,kv_ready,q_ready,out_valid,done;
    wire [2:0] out_index;
    wire [4:0] out_beat;
    wire [63:0] out_m,out_l;
    wire [255:0] out_u;
    score_wave #(.EARLY(EARLY),.STREAM(STREAM)) dut(.*);
    always #3 clk=!clk;
    integer fd,o,i,j,t=0,ik,iq,io,stalls,trial,origin;
    integer vreads,vwrites;
    always @(posedge clk) begin
        if(reset) begin vreads<=0; vwrites<=0; end
        else begin
            vreads<=vreads+dut.col0.fetch+dut.col1.fetch;
            vwrites<=vwrites+dut.col0.commit+dut.col1.commit;
        end
    end
    reg [31:0] keys[0:511],vals[0:511],qs[0:1023];
    reg [31:0] rng=32'h342a8171;
    reg [327:0] held;
    reg locked;
    wire [327:0] packet={out_index,out_beat,out_m,out_l,out_u};
    genvar h;
    generate for(h=0;h<2;h=h+1) begin : row
        reg [127:0] x[0:31],y[0:31];
        integer b;
        always @(posedge clk) if(!reset && trial==1) begin
            if(dut.head[h].forward)
                $fwrite(o,"A %0d %0d %0d %0d\n",t-origin,h,dut.head[h].tag0,dut.head[h].live_base+1);
            if(dut.head[h].write0) x[dut.head[h].w0]=dut.head[h].result0;
            if(dut.head[h].write1) y[dut.head[h].w1]=dut.head[h].result1;
            if(dut.head[h].done0) begin
                $fwrite(o,"R %0d %0d %0d %0d %h %h",t-origin,h,dut.head[h].tag0,dut.head[h].live_base,
                    dut.head[h].maxima0,dut.head[h].denom0);
                for(b=0;b<32;b=b+1) $fwrite(o," %h",x[b]);
                $fwrite(o,"\n");
            end
            if(dut.head[h].done1) begin
                $fwrite(o,"R %0d %0d %0d %0d %h %h",t-origin,h,dut.head[h].tag1,dut.head[h].live_base+1,
                    dut.head[h].maxima1,dut.head[h].denom1);
                for(b=0;b<32;b=b+1) $fwrite(o," %h",y[b]);
                $fwrite(o,"\n");
            end
        end
    end endgenerate
    always @(posedge clk) begin
        t<=t+1;
        if(t>40000) $fatal(1,"timeout");
    end
    initial begin
        fd=$fopen("wave.in","r"); o=$fopen("wave.out","w");
        if(!fd || !o || $fscanf(fd,"%d",stalls)!=1) $fatal(1,"missing input");
        for(i=0;i<512;i=i+1)
            if($fscanf(fd,"%h %h",keys[i],vals[i])!=2) $fatal(1,"short KV");
        for(i=0;i<1024;i=i+1)
            if($fscanf(fd,"%h",qs[i])!=1) $fatal(1,"short Q");
        repeat(3) @(negedge clk);
        for(trial=stalls ? 0 : 1;trial<2;trial=trial+1) begin
            reset=0; start_valid=1; @(posedge clk);
            if(!start_ready) $fatal(1,"bad command");
            @(negedge clk); start_valid=0; origin=t; ik=0; iq=0; io=0; locked=0;
            while(io<256) begin
                rng=rng^(rng<<13);rng=rng^(rng>>17);rng=rng^(rng<<5);
                kv_valid=kv_ready && (!stalls || rng[2:0]!=0);
                q_valid=q_ready && (!stalls || rng[4:3]!=0);
                out_ready=!stalls || rng[8:5]>5;
                k_in=trial ? keys[ik] : 0;
                v_in=trial ? vals[ik] : 0;
                q_in=trial ? qs[iq] : 0;
                @(posedge clk);
                if(kv_valid && kv_ready) ik=ik+1;
                if(q_valid && q_ready) iq=iq+1;
                if(trial) begin
                    if(dut.issue && dut.elem==0)
                        $fwrite(o,"Q %0d %0d %0d\n",t-origin,dut.query,dut.base);
                    for(j=0;j<4;j=j+1) if(dut.valid[j])
                        $fwrite(o,"S %0d %0d %0d %0d %h\n",t-origin,j/2,dut.qi[j*16+:16],
                            dut.ki[j*16+:16],dut.score[j*32+:32]);
                end
                if(locked && (!out_valid || held!==packet)) $fatal(1,"unstable output");
                locked=out_valid && !out_ready;
                held=packet;
                if(out_valid && out_ready) begin
                    if(^packet===1'bx || {out_index,out_beat}!=io || done!==(io==255))
                        $fatal(1,"bad state");
                    $fwrite(o,"O %0d %h %h %h\n",io,out_m,out_l,out_u);
                    io=io+1;
                end
                @(negedge clk);
                if(trial==0 && dut.head[0].live_base===3'd2 && dut.head[0].write0) break;
            end
            kv_valid=0; q_valid=0; out_ready=0;
            if(!trial) begin reset=1; repeat(2) @(negedge clk); end
            else begin
                if(ik!=512 || iq!=1024 || io!=256) $fatal(1,"I/O count");
                $fwrite(o,"T %0d %0d %0d\n",t-origin,vreads,vwrites);
            end
        end
        $fclose(o); $display("PASS"); $finish;
    end
endmodule
