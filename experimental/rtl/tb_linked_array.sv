`timescale 1ns/1ps
module tb_linked_array #(parameter W=4,H=2,C=3,ISOLATE=0,GATED=0);
    localparam B=128/W, N=64;
    reg clk=0,reset=1,start_valid=0,qk_valid=0,uv_valid=0,u_ready=0,done_ready=0;
    wire start_ready,qk_ready,uv_ready,u_valid,done_valid,mismatch;
    reg [C-1:0] load=0;
    reg [$clog2(B)-1:0] load_addr;
    reg [16*W-1:0] k_in,v_in;
    reg inject=0,first=1;
    reg [15:0] remaining=0;
    reg [16*W*H-1:0] q_in;
    reg [32*W*H-1:0] u_in;
    reg [32*H-1:0] m_in,l_in;
    wire [32*W*H-1:0] u_out;
    wire [32*H-1:0] m_out,l_out;
    wire live;
    wire [15:0] left;
    linked_array #(.W(W),.H(H),.C(C),.ISOLATE(ISOLATE),.GATED(GATED)) dut(.*);
    integer slots=0;
    // Count every physical Q/U word pulse, including fill, drain and stalls.
    genvar h0,c0,j0;
    generate if(GATED) begin : check_clocks
        for(h0=0;h0<H;h0=h0+1) for(c0=1;c0<C;c0=c0+1) for(j0=0;j0<B;j0=j0+1) begin : audit
            integer nq=0,nu=0;
            always @(posedge dut.row[h0].cell_block[c0].lane_group.buf_slot.word_clocks.word[j0].q_clock)
                nq=nq+1;
            always @(posedge dut.row[h0].cell_block[c0].lane_group.buf_slot.word_clocks.word[j0].u_clock)
                nu=nu+1;
            always @(posedge clk) if(reset) begin nq=0; nu=0; end
            always @(posedge clk) if(!reset && done_valid && done_ready)
                if(nq!=slots+1 || nu!=slots+1) $fatal(1,"unexpected payload clock count");
        end
    end endgenerate
    always #5 clk=!clk;
    integer ticks=0;
    always @(posedge clk) begin
        if(!reset && mismatch!==0) $fatal(1,"PE phase disagreement");
        if(ticks>2000000) $fatal(1,"timeout");
        ticks<=ticks+1;
    end
    reg [16*W-1:0] keys[0:N*B-1],values[0:N*B-1];
    reg [16*W*H-1:0] qs[0:N*B-1];
    reg [32*W*H-1:0] us[0:N*B-1];
    reg [32*H-1:0] ms[0:N-1],ls[0:N-1];
    reg [32*W*H-1:0] held;
    reg [64*H-1:0] last_meta;
    reg locked;
    reg [31:0] rng=32'h78421eea;
    integer f,o,n,i,b,c,base,slot,retire,push,pop,stall,begin_at,load_at,passes;
    integer port,q_cycles,u_cycles,next_uv,next_out;
    task step_rng;
        begin rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5); end
    endtask
    initial begin
        // Independent ingress and egress. Port is FP16 words/head/clock.
        if(!$value$plusargs("PORT=%d",port)) port=2*W;
        if(port<1) $fatal(1,"invalid port");
        q_cycles=(W+port-1)/port; u_cycles=(2*W+port-1)/port;
        f=$fopen("linked.in","r"); o=$fopen("linked.out","w");
        if(!f || !o || $fscanf(f,"%d %d",n,stall)!=2 || n>N) $fatal(1,"input");
        for(i=0;i<n*B;i=i+1) begin
            if($fscanf(f,"%h %h %h",keys[i],values[i],qs[i])!=3) $fatal(1,"short input");
        end
        // Abort an incomplete transaction. No residual valid state may escape.
        repeat(2) @(negedge clk); reset=0;
        start_valid=1; inject=1; remaining=1; @(negedge clk);
        start_valid=0; qk_valid=1; repeat(7) @(negedge clk);
        reset=1; qk_valid=0; @(negedge clk); reset=0; passes=0;
        for(base=0;base<n;base=base+C) begin
            // Explicitly serialize the entire KV write path at W pairs/cycle.
            // Unused tail columns keep their old data and must be masked.
            load_at=ticks;
            for(c=0;c<C && base+c<n;c=c+1) begin
                load=1<<c;
                for(b=0;b<B;b=b+1) begin
                    load_addr=b; k_in=keys[(base+c)*B+b]; v_in=values[(base+c)*B+b];
                    @(negedge clk);
                end
            end
            load=0; begin_at=ticks; passes=passes+1;
            if(begin_at-load_at!=B*c) $fatal(1,"load duration");
            for(slot=base;slot<n+C-1;slot=slot+1) begin
                retire=slot-C+1; inject=slot<n; first=(base==0);
                remaining=inject ? ((slot-base+1>C) ? C : slot-base+1) : 0;
                m_in=inject ? ms[slot] : 'x; l_in=inject ? ls[slot] : 'x;
                start_valid=1;
                @(posedge clk);
                if(start_ready!==1) $fatal(1,"cannot advance");
                @(negedge clk); start_valid=0;
                for(b=0;b<B;b=b+1) begin
                    q_in=inject ? qs[slot*B+b] : 'x;
                    repeat(q_cycles-1) begin qk_valid=0; @(negedge clk); end
                    step_rng();
                    if(stall && rng[1:0]==0) begin qk_valid=0; @(negedge clk); end
                    qk_valid=1; @(posedge clk);
                    if(qk_ready!==1) $fatal(1,"Q handshake");
                    @(negedge clk);
                end
                qk_valid=0; push=0; pop=0; locked=0;
                next_uv=ticks+u_cycles-1; next_out=ticks;
                while(pop<B) begin
                    step_rng();
                    if(!uv_valid && push<B && ticks>=next_uv) begin
                        u_in=inject ? us[slot*B+push] : 'x;
                        uv_valid=!stall || rng[2:1]!=0;
                    end
                    u_ready=(!stall || rng[5:3]>=3) && ticks>=next_out;
                    @(posedge clk);
                    if(live!==(retire>=base)) $fatal(1,"wrong output slot");
                    if(locked && (!u_valid || held!==u_out)) $fatal(1,"unstable U");
                    locked=u_valid && !u_ready; held=u_out;
                    if(u_valid && u_ready) begin
                        if(pop>=push) $fatal(1,"overwrite hazard");
                        if(live) begin
                            if(^u_out===1'bx) $fatal(1,"undefined U");
                            us[retire*B+pop]=u_out;
                        end
                        pop=pop+1;
                        next_out=ticks+u_cycles;
                    end
                    if(uv_valid && uv_ready) begin
                        push=push+1; next_uv=ticks+u_cycles; @(negedge clk); uv_valid=0;
                    end else @(negedge clk);
                end
                if(push!=B || done_valid!==1) $fatal(1,"missing completion");
                last_meta={m_out,l_out};
                if(stall) repeat(3) begin
                    @(negedge clk);
                    if(done_valid!==1 || last_meta!=={m_out,l_out}) $fatal(1,"unstable state");
                end
                if(live) begin
                    if(left!==0 || ^last_meta===1'bx) $fatal(1,"invalid state");
                    ms[retire]=m_out; ls[retire]=l_out;
                    $fwrite(o,"R %0d %0d %h %h",base,retire,m_out,l_out);
                    for(i=0;i<B;i=i+1) $fwrite(o," %h",us[retire*B+i]);
                    $fwrite(o,"\n");
                end
                done_ready=1; @(negedge clk); done_ready=0;
                slots=slots+1;
            end
            $fwrite(o,"T %0d %0d %0d\n",base,begin_at-load_at,ticks-begin_at);
        end
        $fclose(o); $display("PASS %0d passes",passes); $finish;
    end
endmodule

module tb_l4; tb_linked_array #(.W(4),.H(2),.C(3)) test(); endmodule
module tb_l8; tb_linked_array #(.W(8),.H(2),.C(3)) test(); endmodule
module tb_l2; tb_linked_array #(.W(2),.H(2),.C(3)) test(); endmodule
module tb_l16; tb_linked_array #(.W(16),.H(2),.C(3)) test(); endmodule
module tb_h4; tb_linked_array #(.W(4),.H(4),.C(4)) test(); endmodule
module tb_h8; tb_linked_array #(.W(8),.H(4),.C(4)) test(); endmodule
module tb_i4; tb_linked_array #(.W(4),.H(2),.C(3),.ISOLATE(1)) test(); endmodule
module tb_i8; tb_linked_array #(.W(8),.H(2),.C(3),.ISOLATE(1)) test(); endmodule
module tb_g4; tb_linked_array #(.W(4),.H(2),.C(3),.GATED(1)) test(); endmodule
module tb_g8; tb_linked_array #(.W(8),.H(2),.C(3),.GATED(1)) test(); endmodule
