`timescale 1ns/1ps
module tb_exp_pipe;
    reg clk=0;
    reg [31:0] x;
    wire [31:0] reference, piped;
    reg [31:0] expected [0:4];
    reg [31:0] source [0:4];
    integer fd, count, i, j;
    fp32_exp_neg original (.x(x), .y(reference));
    fp32_exp_pipe pipeline (.clk(clk), .x(x), .y(piped));
    always #5 clk = !clk;

    initial begin
        fd = $fopen("inputs.hex","r");
        if (!fd || $fscanf(fd,"%d\n",count)!=1 || count<1)
            $fatal(1,"Missing test vectors");
        for (i=0; i<count+4; i=i+1) begin
            if (i<count) begin
                if ($fscanf(fd,"%h\n",x)!=1) $fatal(1,"Missing vector %0d",i);
            end else x=32'h7fc00000;
            @(posedge clk);
            for (j=4; j>0; j=j-1) begin
                expected[j]=expected[j-1];
                source[j]=source[j-1];
            end
            expected[0]=reference;
            source[0]=x;
            // Sample after nonblocking assignments settle at the fifth edge.
            @(negedge clk);
            if (i>=4 && ((^piped)===1'bx || piped!==expected[4]))
                $fatal(1,"sample %0d x=%h expected=%h actual=%h",i-4,source[4],expected[4],piped);
        end
        $fclose(fd);
        $display("PASS: %0d exact results at five register stages, one input each cycle",count);
        $finish;
    end
endmodule
