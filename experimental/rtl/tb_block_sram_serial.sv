`timescale 1ns/1ps
module tb_sserial4; tb_serial_pair #(.W(4)) test(); endmodule
module tb_sserial8; tb_serial_pair #(.W(8)) test(); endmodule
module tb_serial_pair #(parameter W=4);
    localparam B=128/W, II=15+W+3*B;
    reg clk=0,reset=1,start_valid=0,last=0,qk_valid=0,v_valid=0,out_ready=0;
    reg [16*W-1:0] q,k,v;
    wire start_ready,qk_ready,v_ready,out_valid,out_last;
    wire [31:0] out_m,out_l,out_u;
    wire sr,qr,vr,ov,ol;
    wire [31:0] m,l,u;
    block_sram_serial #(.LANES(W)) dut(.*);
    block_serial_pe #(.LANES(W)) golden(.start_ready(sr),.qk_ready(qr),
        .v_ready(vr),.out_valid(ov),.out_last(ol),.out_m(m),.out_l(l),.out_u(u),.*);
    always #2.5 clk=!clk;
    reg [31:0] seed=32'h580376aa;
    task randomize_word;
        begin seed=seed^(seed<<13); seed=seed^(seed>>17); seed=seed^(seed<<5); end
    endtask
    function [15:0] finite(input [31:0] bits);
        finite={bits[16],2'b01,bits[12:0]};
    endfunction
    reg [2047:0] query;
    reg held=0;
    reg [96:0] saved;
    integer ticks=0,keys=0,updates=0,emits=0,skips=0,collisions=0;
    always @(posedge clk) begin
        ticks<=ticks+1;
        if(ticks>500000) $fatal(1,"timeout");
        if(reset) held<=0;
        else begin
            if({start_ready,qk_ready,v_ready,out_valid,out_last}!=={sr,qr,vr,ov,ol})
                $fatal(1,"handshake mismatch at %0d",ticks);
            if(dut.write_valid!==golden.write_valid || dut.pe_done!==golden.pe_done)
                $fatal(1,"internal handshake mismatch");
            if(dut.write_valid) begin
                if(^dut.pe_u===1'bx || dut.pe_u!==golden.pe_u) $fatal(1,"state mismatch");
                updates<=updates+1;
                if(v_ready && v_valid) collisions<=collisions+1;
            end
            if(v_ready && v_valid && !dut.first && dut.read_word!==golden.read_word)
                $fatal(1,"old numerator mismatch");
            if(dut.pe_done) begin
                if(^{dut.pe_m,dut.pe_l}===1'bx || {dut.pe_m,dut.pe_l}!=={golden.pe_m,golden.pe_l})
                    $fatal(1,"maximum or denominator mismatch");
                keys<=keys+1;
            end
            if(out_valid) begin
                if(^{out_m,out_l,out_u}===1'bx || {out_m,out_l,out_u}!=={m,l,u})
                    $fatal(1,"output mismatch");
                if(out_ready) emits<=emits+1;
                else skips<=skips+1;
            end
            if(held && (!out_valid || saved!=={out_m,out_l,out_u,out_last})) $fatal(1,"unstable output");
            held<=out_valid && !out_ready;
            saved<={out_m,out_l,out_u,out_last};
        end
    end
    task row(input integer length, input integer stalls, input integer abort_emit);
        integer t,i,j,origin,sent;
        begin
            origin=ticks;
            for(i=0;i<128;i=i+1) begin randomize_word(); query[16*i+:16]=finite(seed); end
            for(t=0;t<length;t=t+1) begin
                start_valid=1; last=t==length-1;
                @(posedge clk); if(!start_ready) $fatal(1,"start");
                @(negedge clk); start_valid=0;
                for(i=0;i<B;i=i+1) begin
                    q=query[i*16*W+:16*W];
                    for(j=0;j<W;j=j+1) begin randomize_word(); k[j*16+:16]=finite(seed); end
                    randomize_word();
                    if(stalls && seed[0]) @(negedge clk);
                    qk_valid=1; @(posedge clk); if(!qk_ready) $fatal(1,"QK");
                    @(negedge clk); qk_valid=0;
                end
                for(i=0;i<B;i=i+1) begin
                    for(j=0;j<W;j=j+1) begin randomize_word(); v[j*16+:16]=finite(seed); end
                    randomize_word();
                    if(stalls) repeat(seed[1:0]) @(negedge clk);
                    v_valid=1;
                    @(posedge clk); while(!v_ready) @(posedge clk);
                    @(negedge clk); v_valid=0;
                end
                while(!dut.pe_done) @(negedge clk);
                @(negedge clk);
            end
            sent=0;
            while(sent<(abort_emit ? 17 : 128)) begin
                randomize_word(); out_ready=!stalls || seed[1:0]!=0;
                @(posedge clk);
                if(!out_valid || out_last!==(sent==127)) $fatal(1,"emit");
                if(out_ready) sent=sent+1;
                @(negedge clk);
            end
            out_ready=0;
            if(!stalls && !abort_emit && ticks-origin!=length*II+128) $fatal(1,"interval mismatch");
            $display("ROW %0d %0d %0d %0d %0d",W,length,stalls,abort_emit,ticks-origin);
            if(abort_emit) begin reset=1; @(negedge clk); reset=0; end
        end
    endtask
    initial begin
        repeat(3) @(negedge clk); reset=0;
        row(3,1,1);
        row(1,0,0); row(2,1,0); row(32,0,0); row(33,1,0); row(65,0,0);
        if(updates!=keys*B || emits!=657 || skips==0 || collisions==0) $fatal(1,"coverage");
        $display("PASS %0d %0d %0d %0d %0d %0d",W,keys,updates,emits,skips,collisions);
        $finish;
    end
endmodule
