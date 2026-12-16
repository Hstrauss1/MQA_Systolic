`timescale 1ns/1ps
module tb_block_c4; tb_block_attention_pe #(.W(4)) test(); endmodule
module tb_block_c8; tb_block_attention_pe #(.W(8)) test(); endmodule
module tb_block_b1; tb_block_attention_pe #(.W(4),.B(1)) test(); endmodule
module tb_block_b7; tb_block_attention_pe #(.W(4),.B(7)) test(); endmodule
module tb_block_attention_pe #(parameter W=4, B=32);
    reg clk=0, reset=1, start_valid=0, last=0, qk_valid=0, v_valid=0, out_ready=0;
    wire start_ready, qk_ready, v_ready, out_valid, out_last;
    reg [16*W-1:0] q,k,v;
    wire [31:0] out_m, out_l, out_u;
    block_attention_pe #(.LANES(W),.BLOCK(B)) dut(.*);
    always #5 clk=!clk;
    reg [2047:0] query, keydata, vals;
    integer tick=0, fd, logfd, n, stalls, rows, abort, t, row, i, j, start_tick, emit_tick;
    reg [31:0] rng=32'hb9511f53;
    reg [96:0] held;
    reg locked;
    task advance;
        begin rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5); end
    endtask
    always @(posedge clk) begin
        tick<=tick+1;
        if(tick>8000000) $fatal(1,"timeout");
    end
    task send_key(input integer end_key);
        begin
            last=end_key; start_valid=1;
            @(posedge clk);
            while (!start_ready) begin
                if(out_valid) $fatal(1,"premature output");
                @(posedge clk);
            end
            @(negedge clk); start_valid=0;
            for (i=0;i<128;i=i+W) begin
                advance();
                if (stalls && rng[1:0]==0) begin qk_valid=0; @(negedge clk); end
                q=query[16*i+:16*W]; k=keydata[16*i+:16*W]; qk_valid=1;
                @(posedge clk); if(qk_ready!==1) $fatal(1,"QK");
                @(negedge clk);
            end
            qk_valid=0;
            for (i=0;i<128;i=i+W) begin
                advance();
                if (stalls && rng[2:1]==0) begin v_valid=0; repeat(3) @(negedge clk); end
                v=vals[16*i+:16*W]; v_valid=1;
                @(posedge clk);
                while (!v_ready) @(posedge clk);
                @(negedge clk);
            end
            v_valid=0;
        end
    endtask
    // Internal debug taps exist only in this testbench.
    reg capture;
    always @(posedge clk) capture<=!reset && dut.phase==dut.MERGE && dut.index==130;
    always @(negedge clk) if(capture) begin
        $fwrite(logfd,"B %d %h %h",tick-start_tick,dut.total_m,dut.total_l);
        for(j=0;j<128;j=j+1) $fwrite(logfd," %h",dut.total_u[j]);
        $fwrite(logfd,"\n");
    end
    initial begin
        fd=$fopen("block.in","r"); logfd=$fopen("block.out","w");
        if (!fd || !logfd || $fscanf(fd,"%d %d %d %d",n,stalls,rows,abort)!=4)
            $fatal(1,"header");
        @(negedge clk); reset=0;
        if(abort) begin
            query='0; keydata='0; vals='0;
            send_key(1);
            while (dut.phase!=dut.MERGE || dut.index!=24) @(negedge clk);
            reset=1; @(negedge clk); reset=0;
        end
        #1;
        for (row=0;row<rows;row=row+1) begin
            if (start_ready!==1) $fatal(1,"not ready for row");
            start_tick=tick;
            if ($fscanf(fd,"%h",query)!=1) $fatal(1,"query");
            for(t=0;t<n;t=t+1) begin
                if ($fscanf(fd,"%h %h",keydata,vals)!=2) $fatal(1,"key input");
                send_key(t==n-1);
            end
            while (!out_valid) @(negedge clk);
            emit_tick=tick;
            // Wait until the debug tap has finished printing the last block.
            #1; $fwrite(logfd,"O %d %h %h",emit_tick-start_tick,out_m,out_l);
            i=0; locked=0;
            while(i<128) begin
                advance(); out_ready=!stalls || rng[0];
                @(posedge clk);
                if(out_valid!==1 || start_ready!==0 || out_last!==(i==127))
                    $fatal(1,"output order");
                if(locked && held!=={out_m,out_l,out_u,out_last}) $fatal(1,"unstable");
                held={out_m,out_l,out_u,out_last}; locked=!out_ready;
                if (out_ready) begin $fwrite(logfd," %h",out_u); i=i+1; end
                @(negedge clk);
            end
            out_ready=0;
            $fwrite(logfd,"\nT %d\n",tick-start_tick);
        end
        $fclose(logfd); $fclose(fd);
        $display("PASS W=%d B=%d n=%d rows=%d",W,B,n,rows); $finish;
    end
endmodule
