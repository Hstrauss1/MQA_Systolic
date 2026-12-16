`timescale 1ns/1ps
module tb_pipe; tb_attention_pe #(.P(1)) test(); endmodule
module tb_direct; tb_attention_pe #(.P(0)) test(); endmodule
module tb_w1; tb_attention_pe test(); endmodule
module tb_w2; tb_attention_pe #(.W(2)) test(); endmodule
module tb_w4; tb_attention_pe #(.W(4)) test(); endmodule
module tb_w8; tb_attention_pe #(.W(8)) test(); endmodule
module tb_w16; tb_attention_pe #(.W(16)) test(); endmodule
module tb_b2; tb_attention_pe #(.W(2),.D(2)) test(); endmodule
module tb_b4; tb_attention_pe #(.W(4),.D(4)) test(); endmodule
module tb_b8; tb_attention_pe #(.W(8),.D(8)) test(); endmodule
module tb_b16; tb_attention_pe #(.W(16),.D(16)) test(); endmodule
module tb_c1; tb_attention_pe #(.W(1),.D(1),.C(1)) test(); endmodule
module tb_c2; tb_attention_pe #(.W(2),.D(2),.C(1)) test(); endmodule
module tb_c4; tb_attention_pe #(.W(4),.D(4),.C(1)) test(); endmodule
module tb_c8; tb_attention_pe #(.W(8),.D(8),.C(1)) test(); endmodule
module tb_c16; tb_attention_pe #(.W(16),.D(16),.C(1)) test(); endmodule
module tb_attention_pe #(parameter P=1, W=1, D=1, C=0);
    reg clk=0, reset=1, start_valid=0, first, qk_valid=0, uv_valid=0;
    reg u_ready=0, done_ready=0;
    reg [31:0] m_in, l_in;
    reg [32*W-1:0] u_in;
    reg [16*D-1:0] q,k;
    reg [16*W-1:0] v;
    wire start_ready, qk_ready, uv_ready, u_valid, done_valid;
    wire [31:0] m_out, l_out, score;
    wire [32*W-1:0] u_out;
    attention_pe #(.PIPE_EXP(P),.LANES(W),.DOT_LANES(D),.OVERLAP(C)) dut(.*);
    always #5 clk=!clk;
    integer tick=0, fd, out, t, jobs, i, j, stalls, begin_at, last_at;
    integer l, port, next_uv;
    reg [31:0] u [0:127];
    reg [32*W-1:0] held;
    reg [15:0] qq,kk,vv;
    reg [15:0] values [0:127];
    reg [95:0] meta;
    reg locked;
    reg [31:0] rng=32'hba51452d;
    always @(posedge clk) begin
        tick<=tick+1;
        if(tick>2000000) $fatal(1,"timeout");
    end
    task step_rng;
        begin rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5); end
    endtask
    initial begin
        if(!$value$plusargs("PORT=%d",port)) port=128;
        if(port<1) $fatal(1,"invalid port");
        fd=$fopen("pe.in","r"); out=$fopen("pe.out","w");
        if (!fd || !out || $fscanf(fd,"%d",jobs)!=1) $fatal(1,"input");
        @(negedge clk); reset=0;
        // Drop an incomplete transaction before the first live query.
        first=1; start_valid=1; @(negedge clk);
        start_valid=0; qk_valid=1; q=16'h3c00; k=q; repeat(13) @(negedge clk);
        reset=1; @(negedge clk); reset=0; qk_valid=0;
        for(t=0;t<jobs;t=t+1) begin
            if($fscanf(fd,"%d %d",first,stalls)!=2) $fatal(1,"missing job");
            if(first) begin
                m_in='x; l_in='x;
                for(i=0;i<128;i=i+1) u[i]='x;
            end
            start_valid=1; begin_at=tick;
            @(posedge clk);
            if(start_ready!==1) $fatal(1,"start");
            @(negedge clk); start_valid=0;
            for(i=0;i<128;i=i+D) begin
                for(l=0;l<D;l=l+1) begin
                    if($fscanf(fd,"%h %h %h",qq,kk,vv)!=3) $fatal(1,"short input");
                    q[16*l+:16]=qq; k[16*l+:16]=kk; values[i+l]=vv;
                end
                step_rng();
                // Assemble a complete beat at port pairs per cycle. QK input
                // starts after start_valid. First UV beat can prefetch early.
                repeat((D+port-1)/port-1) begin qk_valid=0; @(negedge clk); end
                if(stalls && rng[1:0]==0) begin
                    qk_valid=0; @(negedge clk);
                end
                qk_valid=1;
                @(posedge clk);
                if(qk_ready!==1) $fatal(1,"dot handshake");
                @(negedge clk);
            end
            qk_valid=0; i=0; j=0; locked=0; next_uv=tick;
            while(j<128) begin
                step_rng();
                if(!uv_valid && i<128 && tick>=next_uv) begin
                    uv_valid=!stalls || rng[2:1]!=0;
                    for(l=0;l<W;l=l+1) begin
                        u_in[32*l+:32]=u[i+l]; v[16*l+:16]=values[i+l];
                    end
                end
                u_ready=!stalls || rng[4:3]!=0;
                @(posedge clk);
                if(locked && (u_valid!==1 || held!==u_out)) $fatal(1,"unstable u");
                locked=u_valid && !u_ready; held=u_out;
                if(done_valid) $fatal(1,"early done");
                if(u_valid && u_ready) begin
                    if(j>=i || ^u_out===1'bx) $fatal(1,"bad output");
                    for(l=0;l<W;l=l+1) u[j+l]=u_out[32*l+:32];
                    j=j+W;
                end
                if(uv_valid && uv_ready) begin
                    i=i+W; next_uv=tick+(W+port-1)/port; @(negedge clk); uv_valid=0;
                end else @(negedge clk);
            end
            if(i!=128 || done_valid!==1) $fatal(1,"incomplete state");
            meta={score,m_out,l_out}; last_at=tick;
            if(stalls) repeat(3) begin
                @(negedge clk);
                if(done_valid!==1 || meta!=={score,m_out,l_out}) $fatal(1,"unstable done");
            end
            $fwrite(out,"%d %h %h %h",last_at-begin_at,score,m_out,l_out);
            for(j=0;j<128;j=j+1) $fwrite(out," %h",u[j]);
            $fwrite(out,"\n");
            m_in=m_out; l_in=l_out; done_ready=1; @(negedge clk); done_ready=0;
        end
        $fclose(out); $display("PASS: %0d tokens PIPE_EXP=%0d",jobs,P); $finish;
    end
endmodule
