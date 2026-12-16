`timescale 1ns/1ps
module tb_adaptive_select;
    localparam [63:0] MAX = 64'hffffffffffffffff;
    reg clk = 0;
    always #5 clk = !clk;
    reg reset, in_valid, in_last, result_ready;
    reg [1:0] in_id;
    reg [63:0] in_cycles;
    wire in_ready, result_valid, result_available;
    wire [1:0] result_id;
    wire [63:0] result_cycles;
    adaptive_select dut (.*);

    reg waiting;
    reg [1:0] want_id;
    reg [63:0] want_cycles;
    integer completed = 0;
    integer blocked = 0;
    integer replayed = 0;
    reg [31:0] rng = 32'hc0de5107;

    task advance_rng;
        rng = rng ^ (rng << 13);
        rng = rng ^ (rng >> 17);
        rng = rng ^ (rng << 5);
    endtask

    task verify_result;
        if (result_valid !== waiting)
            $fatal(1, "Unexpected result_valid at job %0d", completed);
        if (waiting && (result_id !== want_id || result_cycles !== want_cycles ||
                        result_available !== (want_cycles != MAX)))
            $fatal(1, "Job %0d expected %d/%h, received %d/%h",
                   completed, want_id, want_cycles, result_id, result_cycles);
    endtask

    // Drive on the falling edge and check each transfer at the rising edge.
    task tick;
        @(posedge clk);
        if (reset) begin
            if (result_valid !== 0 || in_ready !== 0)
                $fatal(1, "Handshake during reset");
            waiting = 0;
        end else begin
            verify_result();
            if (in_ready !== (!waiting || result_ready))
                $fatal(1, "Incorrect ready at job %0d", completed);
            if (waiting && !result_ready && in_valid) blocked = blocked + 1;
            if (waiting && result_ready) begin
                completed = completed + 1;
                waiting = 0;
            end
        end
        @(negedge clk);
    endtask

    task abort_work;
        reset = 1;
        tick();
        reset = 0;
        in_valid = 0;
        result_ready = 0;
        tick();
    endtask

    task offer(input [1:0] id, input [63:0] cost, input bit last,
               input integer bubbles, input integer stalls);
        in_valid = 0;
        result_ready = 0;
        repeat (bubbles) tick();
        in_valid = 1;
        in_id = id;
        in_cycles = cost;
        in_last = last;
        // A blocked first candidate must stay on the bus until accepted.
        if (waiting) repeat (stalls) tick();
        result_ready = 1;
        tick();
        in_valid = 0;
    endtask

    task job(input [63:0] a, b, c, input integer winner,
             input integer first, stride, input [7:0] delays);
        integer i, id;
        reg [63:0] costs [0:2];
        costs[0]=a; costs[1]=b; costs[2]=c;
        for (i=0; i<3; i=i+1) begin
            id = (first+i*stride)%3;
            offer(id, costs[id], i==2, (delays >> (2*i)) & 3, delays[7:6]);
        end
        waiting = 1;
        want_id = winner;
        want_cycles = costs[winner];
        verify_result();
    endtask

    integer i, picked, fd, parsed;
    reg [63:0] a, b, c;
    string replay_path;
    initial begin
        in_valid=0; in_last=0; result_ready=0; reset=1; waiting=0;
        in_cycles=0; in_id=0;
        abort_work();
        // Abort both a partial minimum and an unconsumed result.
        offer(0, 0, 0, 0, 0);
        abort_work();
        offer(1, 7, 1, 0, 0);
        waiting=1; want_id=1; want_cycles=7;
        result_ready=0;
        tick();
        abort_work();
        // 10 directed jobs, including signs, saturation, zero, ties,
        // and simultaneous output retirement and next input acceptance.
        job(19, 18, 17, 2, 0, 1, 0);
        job(8, 8, 8, 0, 2, 2, 0);
        job(MAX, MAX, MAX, 0, 1, 1, 8'hff);
        job(MAX, MAX-1, MAX, 1, 0, 1, 8'hc0);
        job(64'h8000000000000000, MAX, 64'h7fffffffffffffff, 2, 1, 1, 8'h32);
        job(MAX, 0, 0, 1, 2, 1, 8'h42);
        job(0, 2, 0, 0, 2, 2, 8'h82);
        job(1, 1, 5, 0, 1, 1, 8'h33);
        job(MAX-2, MAX-1, MAX-3, 2, 0, 1, 8'hff);
        job(5, 20, 30, 0, 1, 1, 8'hff);

        // Reference selects in fixed ID order, independent of wire order.
        for (i=0; i<1024; i=i+1) begin
            advance_rng(); a[63:32]=rng; advance_rng(); a[31:0]=rng;
            advance_rng(); b[63:32]=rng; advance_rng(); b[31:0]=rng;
            advance_rng(); c[63:32]=rng; advance_rng(); c[31:0]=rng;
            if (i%5 == 0) a=MAX;
            if (i%7 == 0) b=c;
            if (i%9 == 0) c=a;
            picked = a<=b && a<=c ? 0 : b<=c ? 1 : 2;
            advance_rng();
            job(a,b,c,picked,i%3,1+(i%2),rng[7:0]);
        end
        if ($value$plusargs("REPLAY=%s", replay_path)) begin
            fd = $fopen(replay_path, "r");
            if (fd == 0) $fatal(1, "Replay file unavailable");
            while (!$feof(fd)) begin
                parsed = $fscanf(fd, "%h %h %h %d\n", a, b, c, picked);
                if (parsed != 4) $fatal(1, "Malformed replay row %0d", replayed+1);
                advance_rng();
                job(a,b,c,picked,replayed%3,1+(replayed%2),rng[7:0]);
                replayed = replayed+1;
            end
            $fclose(fd);
        end
        result_ready = 1;
        tick();
        tick();
        if (completed != 1034+replayed || blocked == 0)
            $fatal(1, "Missing transfers or stall coverage");
        $display("PASS: 10 directed, 1024 seeded, 2 reset-aborts, %0d replayed, %0d blocked cycles", replayed, blocked);
        $finish;
    end
endmodule
