`timescale 1ns/1ps
// Independent reference values and tolerances are checked in check_exp.py.
module tb_exp;
    reg [31:0] x;
    wire [31:0] y;
    fp32_exp_neg dut (.x(x), .y(y));
    integer src, dst, i, count;
    initial begin
        src = $fopen("inputs.hex", "r");
        dst = $fopen("outputs.hex", "w");
        if (!src || !dst) $fatal(1, "Missing stimulus or output file");
        if ($fscanf(src, "%d\n", count) != 1 || count <= 0)
            $fatal(1, "Invalid vector count");
        for (i=0; i<count; i=i+1) begin
            if ($fscanf(src, "%h\n", x) != 1) $fatal(1, "Missing input %0d", i);
            #1;
            if (^y === 1'bx) $fatal(1, "Unknown result for %h", x);
            $fdisplay(dst, "%08h", y);
        end
        $fclose(src);
        $fclose(dst);
        $display("PASS: simulated %0d fp32_exp_neg vectors", count);
        $finish;
    end
endmodule
