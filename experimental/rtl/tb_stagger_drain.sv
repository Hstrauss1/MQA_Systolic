`timescale 1ns/1ps
module tb_stagger_drain #(parameter C=216,K=20,II=71);
    reg clk=0,reset=1,ready=1,early=0,middle=0,late=0;
    wire valid,meta,last,finish;
    wire [$clog2(C)-1:0] position;
    wire [15:0] index;
    wire [4:0] word;
    stagger_drain #(.C(C),.K(K)) dut(.*);
    always #1 clk=!clk;
    integer i,beat=0,row=0;
    initial begin
        repeat (2) @(negedge clk);
        reset=0;
        for(i=0;i<2*K*II+33*C+2;i=i+1) begin
            early=i==0; middle=i==K*II; late=i==2*K*II;
            @(posedge clk);
            if(valid) begin
                if(meta!==(beat==0) || last!==(beat==32) || (beat>0 && word!==beat-1))
                    $fatal(1,"wrong packet framing");
                if(meta) $display("R %0d %0d %0d %0d",row,position,index,i-1);
                if(last) begin row=row+1; beat=0; end else beat=beat+1;
                if(finish) begin
                    if(row!=C || !last) $fatal(1,"early finish");
                    $display("PASS %0d",i-K*II);
                    $finish;
                end
            end
            @(negedge clk);
        end
        $fatal(1,"timeout");
    end
endmodule
