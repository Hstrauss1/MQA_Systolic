`timescale 1ns/1ps
module tb_serial_c4; tb_block_serial_pe #(.W(4)) test(); endmodule
module tb_serial_c8; tb_block_serial_pe #(.W(8)) test(); endmodule
module tb_block_serial_pe #(parameter W=4);
    reg clk=0, reset=1, start_valid=0, last=0, qk_valid=0, v_valid=0, out_ready=0;
    wire start_ready, qk_ready, v_ready, out_valid, out_last;
    reg [16*W-1:0] q,k,v;
    wire [31:0] out_m,out_l,out_u;
    block_serial_pe #(.LANES(W)) dut(.*);
    always #5 clk=!clk;
    reg [2047:0] query, keydata, vals;
    integer tick=0, fd, logfd, n, stalls, rows, abort, t, row, i, start_tick;
    always @(posedge clk) begin
        tick<=tick+1;
        if(tick>8000000) $fatal(1,"timeout");
    end
    initial begin
        fd=$fopen("block.in","r"); logfd=$fopen("block.out","w");
        if (!fd || !logfd || $fscanf(fd,"%d %d %d %d",n,stalls,rows,abort)!=4 ||
            stalls || abort) $fatal(1,"bad header or unsupported stalls/reset");
        @(negedge clk); reset=0; #1;
        for(row=0;row<rows;row=row+1) begin
            if (start_ready!==1) $fatal(1,"row");
            start_tick=tick;
            if($fscanf(fd,"%h",query)!=1) $fatal(1,"query");
            for(t=0;t<n;t=t+1) begin
                if($fscanf(fd,"%h %h",keydata,vals)!=2) $fatal(1,"key");
                last=t==n-1; start_valid=1;
                @(posedge clk); while(!start_ready) @(posedge clk);
                @(negedge clk); start_valid=0;
                for(i=0;i<128;i=i+W) begin
                    q=query[16*i+:16*W]; k=keydata[16*i+:16*W]; qk_valid=1;
                    @(posedge clk); if(qk_ready!==1) $fatal(1,"QK");
                    @(negedge clk);
                end
                qk_valid=0;
                for(i=0;i<128;i=i+W) begin
                    v=vals[16*i+:16*W]; v_valid=1;
                    @(posedge clk); while (!v_ready) @(posedge clk);
                    @(negedge clk);
                end
                v_valid=0;
            end
            while(!out_valid) @(negedge clk);
            $fwrite(logfd,"O %d %h %h",tick-start_tick,out_m,out_l);
            out_ready=1;
            for(i=0;i<128;i=i+1) begin
                @(posedge clk);
                if(out_valid!==1 || start_ready!==0 || out_last!==(i==127))
                    $fatal(1,"output order");
                $fwrite(logfd," %h",out_u);
                @(negedge clk);
            end
            out_ready=0;
            $fwrite(logfd,"\nT %d\n",tick-start_tick);
        end
        $fclose(logfd); $fclose(fd); $finish;
    end
endmodule
