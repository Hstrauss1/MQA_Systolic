`timescale 1ns/1ps
// Functional model from the CLKGATE_X1 IQ state table. Never synthesize this file.
module CLKGATE_X1(input wire CK,E,output wire GCK);
    reg iq;
    always @(CK or E) if(!CK) iq <= E;
    assign GCK=CK & iq;
endmodule

module tb_gate_sram;
    reg clk=0;
    reg [49:0] ce=0,we=0;
    wire [49:0] gck;
    reg [4:0] addr;
    reg [63:0] wd;
    wire [63:0] plain [0:49],gated [0:49];
    integer edges [0:49];
    genvar i;
    generate for(i=0;i<50;i=i+1) begin: bank
        initial edges[i]=0;
        CLKGATE_X1 gate(.CK(clk),.E(ce[i]),.GCK(gck[i]));
        always @(posedge gck[i]) edges[i]=edges[i]+1;
        fakeram45_32x64 a(clk,ce[i],we[i],addr,wd,~64'd0,plain[i]);
        fakeram45_32x64 b(gck[i],ce[i],we[i],addr,wd,~64'd0,gated[i]);
    end endgenerate
    integer fd,n=0,j,r,events=0;
    reg [49:0] en;
    task cycle;
        begin
            en=ce;
            #3 clk=1;
            #1;
            if(gck!==en) $fatal(1,"clock enable error");
            for(j=0;j<50;j=j+1) begin
                if(edges[j]!=={31'd0,en[j]}) $fatal(1,"rise count");
                if(en[j] && !we[j] && plain[j]!==gated[j]) $fatal(1,"read mismatch");
                events=events+en[j];
            end
            // Toggle E halfway through the high phase. Neither a second
            // pulse nor truncation of an active pulse is permitted.
            ce=~en;
            #1;
            if(gck!==en) $fatal(1,"high-phase glitch");
            clk=0;
            #1;
            if(gck!==0) $fatal(1,"failed to close clock");
            for(j=0;j<50;j=j+1) begin
                if(edges[j]!=={31'd0,en[j]}) $fatal(1,"extra edge");
                edges[j]=0;
            end
        end
    endtask
    initial begin
        for(r=0;r<32;r=r+1) begin
            ce=~50'd0; we=ce; addr=r; wd={r,~r}; cycle;
        end
        events=0;
        fd=$fopen("events.hex","r");
        if(fd==0) $fatal(1,"no trace");
        while($fscanf(fd,"%h %h",ce,we)==2) begin
            addr=(n*13+n/32)%32; wd={32'hdeadcafe,n}; cycle; n=n+1;
        end
        $display("PASS %0d cycles %0d pulses",n,events);
        // Observe all stored contents after replay including late writes.
        for(r=0;r<32;r=r+1) begin
            ce=~50'd0; we=0; addr=r; cycle;
        end
        $display("PASS final readback");
        $finish;
    end
endmodule
