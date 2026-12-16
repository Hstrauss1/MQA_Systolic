`timescale 1ns/1ps
module tb_prefill_sequencer;
    reg clk=0;
    always #5 clk = !clk;
    reg reset, job_valid, cmd_ready;
    reg [31:0] tokens, cols, slots;
    reg [1:0] selected_id;
    wire job_ready, cmd_valid, cmd_last;
    wire [31:0] cmd_lo, cmd_hi, cmd_start, cmd_stop, cmd_local;
    prefill_sequencer dut (.*);

    integer jobs=0, commands=0, stalled=0;
    reg [31:0] rng=32'hca55a701;
    task clear;
        reset=1;
        cmd_ready=1;
        @(posedge clk);
        if (cmd_valid !== 0 || job_ready !== 0) $fatal(1,"Handshake during reset");
        @(negedge clk);
        reset=0;
        cmd_ready=0;
        @(posedge clk);
        if (cmd_valid !== 0 || job_ready !== 1) $fatal(1,"Stale command");
        @(negedge clk);
    endtask

    task launch(input [31:0] n, w, input [1:0] id, input [31:0] s);
        tokens=n; cols=w; selected_id=id; slots=s;
        job_valid=1;
        @(posedge clk);
        if (job_ready !== 1) $fatal(1,"Unexpected pending commands after job %0d",jobs);
        @(negedge clk);
        job_valid=0;
        // Poison host signals so no command can rely on live geometry.
        tokens='x; cols='x; selected_id='x; slots='x;
    endtask

    task check_cmd(input [31:0] lo, hi, a, b, loc, input bit last);
        integer delay;
        rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
        delay=rng[1:0];
        stalled=stalled+delay;
        repeat (delay+1) begin
            cmd_ready=(delay==0);
            @(posedge clk);
            if (cmd_valid !== 1 || job_ready !== (last && cmd_ready) ||
                {cmd_lo,cmd_hi,cmd_start,cmd_stop,cmd_local,cmd_last} !==
                {lo,hi,a,b,loc,last})
                $fatal(1,"Mismatch at job %0d command %0d got %h %h %h %h %h %b expected %h %h %h %h %h %b",
                       jobs,commands,cmd_lo,cmd_hi,cmd_start,cmd_stop,cmd_local,cmd_last,lo,hi,a,b,loc,last);
            @(negedge clk);
            delay=delay-1;
        end
        cmd_ready=0;
        commands=commands+1;
        if (last) jobs=jobs+1;
    endtask

    reg [31:0] n, w, s, lo, hi, a, b, loc;
    reg [1:0] id;
    integer fd, i, count, cases, t, directed;
    string path;
    initial begin
        job_valid=0;
        clear();
        launch(9,4,0,0);
        check_cmd(0,9,0,4,9,0);
        check_cmd(4,9,4,8,9,0);
        check_cmd(8,9,8,9,9,1);
        launch(3,4,1,0);
        check_cmd(0,3,0,3,3,1);
        launch(1,'1,2,0);
        check_cmd(0,1,0,1,1,1);
        launch(5,3,2,1);
        check_cmd(0,4,0,3,3,0);
        check_cmd(3,4,3,5,3,0);
        check_cmd(4,5,0,3,4,0);
        check_cmd(4,5,3,5,4,1);
        // Both next-group and next-tile sums exceed UINT32_MAX.
        launch('1,32'h80000000,1,32'h60000000);
        check_cmd(0,32'he0000000,0,32'h80000000,32'h80000000,0);
        check_cmd(32'h80000000,32'he0000000,32'h80000000,'1,32'h80000000,0);
        check_cmd(32'he0000000,'1,0,32'h80000000,32'he0000000,0);
        check_cmd(32'he0000000,'1,32'h80000000,'1,32'he0000000,1);
        // Infeasible grouped job emits nothing. Then abort a live scan.
        launch(8,2,1,0);
        @(posedge clk);
        if (cmd_valid !== 0 || job_ready !== 1) $fatal(1,"Invalid plan accepted");
        @(negedge clk);
        launch(8,2,0,1);
        check_cmd(0,8,0,2,7,0);
        clear();
        // Replace a retiring one-tile job on the same edge.
        launch(4,4,0,0);
        cmd_ready=1; job_valid=1; tokens=8; cols=8; slots=1; selected_id=2;
        @(posedge clk);
        if ({cmd_valid,cmd_last,job_ready,cmd_hi} !== {3'b111,32'd4})
            $fatal(1,"Cannot replace completed job");
        @(negedge clk);
        job_valid=0;
        check_cmd(0,8,0,8,8,1);
        directed=commands;
        jobs=0;
        cases=0;
        if ($value$plusargs("REPLAY=%s",path)) begin
            fd=$fopen(path,"r");
            if (!fd || $fscanf(fd,"%d\n",cases)!=1) $fatal(1,"Invalid replay");
            for (i=0;i<cases;i=i+1) begin
                if ($fscanf(fd,"%h %h %h %h %d\n",n,w,id,s,count)!=5 || count<1)
                    $fatal(1,"Invalid job %0d",i);
                launch(n,w,id,s);
                for (t=0;t<count;t=t+1) begin
                    if ($fscanf(fd,"%h %h %h %h %h\n",lo,hi,a,b,loc)!=5)
                        $fatal(1,"Missing command %0d",t);
                    check_cmd(lo,hi,a,b,loc,t==count-1);
                end
            end
            $fclose(fd);
        end
        @(posedge clk);
        if (cmd_valid !== 0 || job_ready !== 1 || stalled==0 || jobs!=cases)
            $fatal(1,"Incomplete simulation");
        $display("PASS: directed tests, %0d replay jobs, %0d replay commands, %0d stall cycles",
                 jobs,commands-directed,stalled);
        $finish;
    end
endmodule
