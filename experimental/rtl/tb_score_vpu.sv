`timescale 1ns/1ps
module tb_score_vpu #(parameter LANES=4);
    localparam B=128/LANES;
    reg clk=0,reset=1,start_valid=0,first=0,uv_valid=0,u_ready=0,done_ready=0;
    reg [31:0] score,m_in,l_in;
    reg [32*LANES-1:0] u_in;
    reg [16*LANES-1:0] v;
    wire [32*LANES-1:0] u_out;
    wire start_ready,uv_ready,u_valid,done_valid;
    wire [31:0] m_out,l_out;
    score_vpu #(.LANES(LANES)) dut(.*);
    always #3 clk=!clk;
    integer tick=0;
    always @(posedge clk) begin
        tick<=tick+1;
        if(tick>500000) $fatal(1,"timeout");
    end
    reg [32*LANES-1:0] old[0:B-1],expected[0:B-1],held;
    reg [16*LANES-1:0] vals[0:B-1];
    reg [31:0] target_m,target_l,rng=32'h865bed19;
    reg lock,keep;
    integer fd,count,job,i,mode,base,ip,op,finished,dwait,span,total,block;
    initial begin
        fd=$fopen("vpu.in","r");
        if(!fd || $fscanf(fd,"%d",count)!=1) $fatal(1,"input");
        repeat(2) @(negedge clk);
        // Abort an outstanding result, without accepting any output.
        reset=0; start_valid=1; first=1; score=32'h3f800000;
        @(negedge clk); start_valid=0; uv_valid=1; v=0;
        while(!u_valid) @(negedge clk);
        repeat(2) @(negedge clk);
        reset=1; uv_valid=0;
        @(negedge clk);
        if(u_valid || done_valid || start_ready || uv_ready) $fatal(1,"reset");
        reset=0;
        for(mode=0;mode<2;mode=mode+1) begin
            total=0;
            if(mode) begin
                $rewind(fd);
                if($fscanf(fd,"%d",count)!=1) $fatal(1,"rewind");
            end
            for(job=0;job<count;job=job+1) begin
                if($fscanf(fd,"%d %h %h %h %h %h",first,score,m_in,l_in,target_m,target_l)!=6)
                    $fatal(1,"short command");
                for(i=0;i<B;i=i+1)
                    if($fscanf(fd,"%h %h %h",old[i],vals[i],expected[i])!=3) $fatal(1,"short beat");
                if(first) begin m_in='x; l_in='x; end
                base=tick; start_valid=1;
                @(posedge clk);
                if(!start_ready || u_valid || done_valid || uv_ready) $fatal(1,"start");
                @(negedge clk); start_valid=0; first='x; score='x; m_in='x; l_in='x;
                ip=0; op=0; finished=0; dwait=0; lock=0; keep=0; block=mode ? 7 : 0;
                while(!finished) begin
                    rng=rng^(rng<<13);rng=rng^(rng>>17);rng=rng^(rng<<5);
                    uv_valid=keep || (ip<B && (!mode || rng[1:0]!=0));
                    if(mode && !keep && !uv_ready) uv_valid=0;
                    u_ready=!mode || rng[4:2]>=3;
                    if(u_valid && op==B-1 && block>0) begin u_ready=0; block=block-1; end
                    done_ready=!mode || dwait>=3;
                    u_in=uv_valid ? old[ip] : 'x;
                    v=uv_valid ? vals[ip] : 'x;
                    @(posedge clk);
                    if(start_ready) $fatal(1,"early restart");
                    if(lock && (!u_valid || held!==u_out)) $fatal(1,"output changed under stall");
                    held=u_out;lock=u_valid && !u_ready;
                    keep=uv_valid && !uv_ready;
                    if(u_valid && u_ready) begin
                        if(op>=ip || u_out!==expected[op])
                            $fatal(1,"bad result job %0d beat %0d got %h expected %h",job,op,u_out,expected[op]);
                        if(!mode && tick-base!=14+2*op) $fatal(1,"output cadence");
                        op=op+1;
                    end
                    if(uv_valid && uv_ready) begin
                        if(!mode && tick-base!=11+2*ip) $fatal(1,"UV cadence");
                        ip=ip+1;
                    end
                    if(done_valid) begin
                        if(ip!=B || op!=B || u_valid || m_out!==target_m || l_out!==target_l)
                            $fatal(1,"terminal data job %0d M=%h L=%h expected %h %h",job,m_out,l_out,target_m,target_l);
                        dwait=dwait+1;
                        if(done_ready) finished=1;
                    end else if(dwait!=0) $fatal(1,"metadata lost");
                    @(negedge clk);
                end
                span=tick-base;
                if(!mode && span!=14+2*B) $fatal(1,"duration %0d",span);
                total=total+span;
            end
            $display("PASS lanes=%0d mode=%0d count=%0d cycles=%0d",LANES,mode,count,total);
        end
        $finish;
    end
endmodule
