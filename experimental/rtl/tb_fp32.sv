`timescale 1ns/1ps
module tb_fp32;
    reg [31:0] a, b, ref_add, ref_mul;
    wire [31:0] sum, product;
    integer fd, count, i;
    fp32_add adder(.a(a), .b(b), .y(sum));
    fp32_mul multiplier(.a(a), .b(b), .y(product));
    initial begin
        fd = $fopen("vectors.txt", "r");
        if (!fd || $fscanf(fd, "%d", count) != 1 || count <= 0)
            $fatal(1, "Missing FP32 vectors");
        for (i = 0; i < count; i = i + 1) begin
            if ($fscanf(fd, "%h %h %h %h", a, b, ref_add, ref_mul) != 4)
                $fatal(1, "Malformed vector %0d", i);
            #1;
            if (sum !== ref_add || product !== ref_mul)
                $fatal(1, "Vector %0d a=%h b=%h add=%h expected=%h mul=%h expected=%h",
                       i, a, b, sum, ref_add, product, ref_mul);
        end
        $fclose(fd);
        $display("PASS: %0d add and %0d multiply vectors", count, count);
        $finish;
    end
endmodule
