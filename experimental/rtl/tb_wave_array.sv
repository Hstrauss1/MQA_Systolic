module tb_wave_array #(parameter N=8,H=2,L=4,W=4,BARRIER=0,QSTREAM=0,STRIPE=0,LEAN=0);
    localparam B=128/W;
    reg clk=0,reset=1,start_valid=0,kv_valid=0,q_valid=0,out_ready=0;
    reg [63:0] k_in,v_in;
    reg [64*H-1:0] q_in;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] out_index;
    wire [32*H-1:0] out_m,out_l;
    wire [128*H-1:0] out_u;
    wire [192*H+17:0] packet={out_index,out_meta,out_last,out_m,out_l,out_u};
    reg [192*H+17:0] held;
    reg locked;
    wave_array #(.N(N),.H(H),.L(L),.W(W),.BARRIER(BARRIER),.QSTREAM(QSTREAM),.STRIPE(STRIPE),.LEAN(LEAN)) dut(.*);
    always #3 clk=!clk;
    integer fd,o,i,j,t=0,ik,iq,io,stall,origin,trial,d,seed;
    integer qr,kr,vr,ur,uw,waits,overlap_lost;
    reg [63:0] keys[0:N*32-1],vals[0:N*32-1];
    reg [64*H-1:0] queries[0:N*32-1];
    reg [31:0] rng;
    always @(posedge clk) begin
        t<=t+1;
        if(t>500000) $fatal(1,"timeout");
    end
    genvar a,h;
    generate for(a=0;a<L;a=a+1) begin : monitor
        integer el,q,b;
        always @(posedge clk) begin
            if(reset) el=0;
            else if(dut.stream_valid[a]) begin
                q=dut.tq[a*16+:16]; b=dut.tk[a*16+:16];
                if(q>=N || b>=N || b>q || b%2!=0) $fatal(1,"tag");
                if(dut.kstream[a*32+:32]!=={keys[(b+1)*32+el/4][16*(el%4)+:16],
                                           keys[b*32+el/4][16*(el%4)+:16]})
                    $fatal(1,"K relay lane=%0d b=%0d q=%0d el=%0d",a,b,q,el);
                el=(el+1)%128;
            end
        end
        for(h=0;h<H;h=h+1) begin : verify_q
            integer e;
            always @(posedge clk) begin
                if(reset) e=0;
                else if(dut.stream_valid[a]) begin
                    if(dut.qstream[(a*H+h)*16+:16]!==
                       queries[dut.tq[a*16+:16]*32+e/4][64*h+16*(e%4)+:16]) $fatal(1,"Q mismatch");
                    e=(e+1)%128;
                end
            end
        end
    end
    for(h=0;h<H;h=h+1) begin : trace
        integer jx;
        always @(posedge clk) if(!reset && trial) begin
            for(jx=2*h;jx<2*h+2;jx=jx+1)
                if(dut.valid[jx]) $fwrite(o,"S %0d %0d %0d %0d %h\n",t-origin,h,
                    dut.qi[16*jx+:16],dut.ki[16*jx+:16],dut.score[32*jx+:32]);
            if(dut.row[h].expected_meta) $fwrite(o,"M %0d %0d %0d %0d %h %h\n",t-origin,h,
                dut.row[h].mq,dut.row[h].mk,dut.row[h].final_m,dut.row[h].final_l);
            if(dut.row[h].commit) $fwrite(o,"U %0d %0d %0d %0d %0d %h\n",t-origin,h,
                dut.row[h].wq,dut.row[h].wk,dut.row[h].wb,dut.row[h].result);
        end
    end endgenerate
    initial begin
        fd=$fopen("mesh.in","r"); o=$fopen("mesh.out","w");
        if(!fd || !o || $fscanf(fd,"%d %d",stall,seed)!=2) $fatal(1,"input");
        for(i=0;i<N*32;i=i+1)
            if($fscanf(fd,"%h %h",keys[i],vals[i])!=2) $fatal(1,"short KV");
        for(i=0;i<N*32;i=i+1)
            if($fscanf(fd,"%h",queries[i])!=1) $fatal(1,"short Q");
        repeat(3) @(negedge clk);
        for(trial=stall ? 0 : 1;trial<=1;trial=trial+1) begin
            reset=0; start_valid=1; @(posedge clk); if(!start_ready) $fatal(1,"command");
            @(negedge clk); start_valid=0; origin=t; ik=0; iq=0; io=0; locked=0;
            qr=0; kr=0; vr=0; ur=0; uw=0; waits=0; overlap_lost=0; rng=seed;
            while(io<33*N) begin
                rng=rng^(rng<<13);rng=rng^(rng>>17);rng=rng^(rng<<5);
                kv_valid=kv_ready && (!stall || rng[2:1]!=0);
                q_valid=q_ready && (!stall || rng[4:3]!=0);
                out_ready=!stall || rng[8:6]>=3;
                if(stall && !locked && (out_meta || out_last)) out_ready=0;
                k_in=kv_valid ? keys[ik] : 'x;
                v_in=kv_valid ? vals[ik] : 'x;
                q_in=q_valid ? queries[iq] : 'x;
                @(posedge clk);
                if(dut.launch && trial) $fwrite(o,"Q %0d %0d %0d\n",t-origin,dut.pos,dut.base);
                if(STRIPE && $countones(dut.kread)!=2*$countones(dut.fetch))
                    $fatal(1,"overlapping key bank requests");
                for(j=0;j<N;j=j+1) begin qr=qr+dut.qread[j]*H; kr=kr+dut.kread[j]; end
                vr=vr+(dut.get0[0]+dut.get1[0])*(W/4);
                ur=ur+(dut.row[0].restore || dut.extract)*(W/2)*H;
                uw=uw+dut.row[0].commit*(W/2)*H;
                if(kv_valid && kv_ready) ik=ik+1;
                if(q_valid && q_ready) iq=iq+1;
                if(dut.slot && !dut.launch) overlap_lost=overlap_lost+1;
                if((kv_ready&&!kv_valid)||(q_ready&&!q_valid&&(!QSTREAM || dut.filled==0)) ||
                   (out_valid&&!out_ready)) waits=waits+1;
                if(locked && (!out_valid || held!==packet)) $fatal(1,"output changed");
                held=packet; locked=out_valid && !out_ready;
                if(out_valid && out_ready) begin
                    if(^packet===1'bx || out_index!=io/33 || out_meta!=(io%33==0) ||
                       out_last!=(io%33==32) || done!==(io==33*N-1)) $fatal(1,"bad output");
                    $fwrite(o,"O %0d %h %h %h\n",io,out_m,out_l,out_u);
                    io=io+1;
                end
                @(negedge clk);
                if(!trial && dut.row[0].commit && dut.row[0].wk==3) break;
            end
            kv_valid=0; q_valid=0; out_ready=0;
            if(!trial) begin reset=1; repeat(2) @(negedge clk); end
            else begin
                if(ik!=32*N || iq!=32*N || io!=33*N || !start_ready) $fatal(1,"bad transfer count");
                $fwrite(o,"T %0d %0d %0d %0d %0d %0d %0d %0d\n",t-origin,waits,kr,qr,vr,ur,uw,overlap_lost);
            end
        end
        $fclose(o); $display("PASS"); $finish;
    end
endmodule
