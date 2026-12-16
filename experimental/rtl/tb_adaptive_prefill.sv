`timescale 1ns/1ps
module tb_adaptive_prefill;
    reg clk=0, reset=1, job_valid=0, cmd_ready=0;
    always #5 clk=!clk;
    reg [31:0] tokens, cols, slots, cached_slots, observed, threshold;
    reg [63:0] slow_spill, slow_group, slow_hybrid, fast_spill, fast_group, fast_hybrid;
    wire job_ready, cmd_valid, cmd_last;
    wire [31:0] cmd_lo, cmd_hi, cmd_start, cmd_stop, cmd_local;
    wire [1:0] cmd_policy;
    adaptive_prefill dut (.*);
    integer f, jobs, i, j, k, count, commands=0;
    reg [1:0] policy;
    reg [31:0] lo, hi, a, b, loc;
    initial begin
        f=$fopen("combined.txt","r");
        if(!f || $fscanf(f,"%d",jobs)!=1) $fatal(1,"missing input");
        @(negedge clk); reset=0;
        for(i=0;i<jobs;i=i+1) begin
            if($fscanf(f,"%h %h %h %h %h %h %h %h %h %h %h %h %h %d",
                       tokens,cols,slots,cached_slots,observed,threshold,
                       slow_spill,slow_group,slow_hybrid,fast_spill,fast_group,fast_hybrid,
                       policy,count)!=14 || count<1) $fatal(1,"input");
            job_valid=1;
            @(posedge clk);
            if(job_ready!==1 || cmd_valid!==0) $fatal(1,"not idle");
            @(negedge clk); job_valid=0;
            tokens='x; cols='x; observed='x; slow_group='x; fast_hybrid='x;
            repeat(3) begin
                @(posedge clk);
                if(job_ready!==0 || cmd_valid!==0) $fatal(1,"setup");
                @(negedge clk);
            end
            for(j=0;j<count;j=j+1) begin
                if($fscanf(f,"%h %h %h %h %h",lo,hi,a,b,loc)!=5) $fatal(1,"short input");
                for(k=(i+j)%4;k>=0;k=k-1) begin
                    cmd_ready=k==0;
                    @(posedge clk);
                    if(cmd_valid!==1 || job_ready!==0 || cmd_last!==(j==count-1) ||
                       {cmd_policy,cmd_lo,cmd_hi,cmd_start,cmd_stop,cmd_local} !==
                       {policy,lo,hi,a,b,loc}) $fatal(1,"job %d command %d",i,j);
                    @(negedge clk);
                end
                commands=commands+1;
            end
        end
        $display("PASS: %0d jobs, %0d commands, four setup cycles",jobs,commands);
        $finish;
    end
endmodule
