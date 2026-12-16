`timescale 1ns/1ps
module tb_carry_row;
    reg clk = 0;
    always #5 clk = !clk;
    wire [7:0] done;
    row_case #(1, 32, 0)   a(clk, done[0]);
    row_case #(1, 32, 1)   b(clk, done[1]);
    row_case #(4, 32, 0)   c(clk, done[2]);
    row_case #(4, 32, 1)   d(clk, done[3]);
    row_case #(5, 2080, 0) e(clk, done[4]);
    row_case #(5, 2080, 1) f(clk, done[5]);
    row_case #(16, 4160, 0) g(clk, done[6]);
    row_case #(16, 4160, 1) h(clk, done[7]);
    initial begin
        wait (&done);
        $display("PASS: 8 configurations x 132 jobs, 16 reset-abort tests");
        $finish;
    end
    initial #500000 $fatal(1, "Timeout");
endmodule

module row_case #(parameter C=4, W=32, ALT=0)(input wire clk, output reg done);
    reg reset, start_valid, kv_valid, trace_ready, result_ready;
    reg [31:0] token_count, kv_tag;
    reg [W-1:0] seed;
    wire start_ready, kv_ready, trace_valid, trace_reverse, result_valid;
    wire [31:0] trace_column, trace_tag;
    wire [W-1:0] trace_state, result;
    carry_row #(.COLUMNS(C), .STATE_BITS(W), .ALTERNATE(ALT)) dut (.*);

    function automatic [31:0] tag_for(input integer j);
        tag_for = 32'h90b37d19 + 32'h4567a123 * j;
    endfunction

    task begin_job(input integer n);
        @(negedge clk);
        reset = 0;
        start_valid = 1;
        token_count = n;
        seed = {W{1'b1}} ^ n;
        @(posedge clk);
        if (start_ready !== 1) $fatal(1, "%m start not accepted");
        @(negedge clk);
        start_valid = 0;
    endtask

    task check_job(input integer n, input bit stalls);
        integer loaded, seen, cycles, col;
        bit rev;
        reg [W-1:0] expected, next_value;
        begin_job(n);
        loaded = 0;
        seen = 0;
        cycles = 0;
        expected = seed;
        while (seen < n) begin
            kv_valid = kv_ready && (!stalls || cycles%3 != 0);
            trace_ready = !stalls || cycles%4 != 2;
            kv_tag = tag_for(loaded);
            @(posedge clk);
            if (result_valid || start_ready) $fatal(1, "%m early finish");
            if (kv_valid && kv_ready) loaded++;
            if (trace_valid) begin
                rev = ALT && ((seen/C)%2);
                col = rev ? C-1-seen%C : seen%C;
                next_value = ((expected << 1) | (expected >> (W-1))) ^ tag_for(seen);
                if (seen >= loaded || trace_tag !== tag_for(seen) ||
                    trace_column !== col || trace_reverse !== rev ||
                    trace_state !== next_value)
                    $fatal(1, "%m order/state mismatch n=%0d i=%0d", n, seen);
                if (trace_ready) begin
                    expected = next_value;
                    seen++;
                end
            end
            cycles++;
            @(negedge clk);
        end
        kv_valid = 0;
        if (loaded != n || (!stalls && n > 0 && cycles != 2*n+(n-1)/C))
            $fatal(1, "%m wrong load count or boundary latency n=%0d", n);
        repeat (3) begin
            @(posedge clk);
            if (result_valid !== 1 || result !== expected || trace_valid ||
                kv_ready || start_ready) $fatal(1, "%m result hold failed n=%0d", n);
        end
        @(negedge clk);
        result_ready = 1;
        @(posedge clk);
        @(negedge clk);
        result_ready = 0;
    endtask

    task abort_job(input bit during_run);
        begin_job(3*C+1);
        kv_valid = 1;
        kv_tag = 17;
        trace_ready = 0;
        if (during_run) begin
            repeat (C) @(posedge clk);
            @(negedge clk);
            if (!trace_valid) $fatal(1, "%m expected active run");
        end
        reset = 1;
        @(posedge clk);
        @(negedge clk);
        kv_valid = 0;
    endtask

    integer n;
    initial begin
        done=0; reset=1; start_valid=0; kv_valid=0; trace_ready=0; result_ready=0;
        abort_job(0);
        abort_job(1);
        for (n=0; n<=65; n=n+1) begin
            check_job(n, 0);
            check_job(n, 1);
        end
        $display("PASS: columns=%0d state_bits=%0d alternate=%0d", C, W, ALT);
        done=1;
    end
endmodule
