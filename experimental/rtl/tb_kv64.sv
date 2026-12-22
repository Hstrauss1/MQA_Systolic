// Stage and link observations come from the DUT. Drive only the two input
// interfaces. Global enable freezes every register on an external pause.
`timescale 1ns/1ps
module tb_kv64;
    localparam H=`KH,C=`KC,P=`KP,D=128,L=`KL,U=`KU,T=C*P,S=64*(D+2);
    reg clk=0,reset=1,start=0,enable=1;
    integer causal,decode,pauses,detail,repeat_count;
    reg [63:0] km[0:T*D-1],vm[0:T*D-1],qm[0:H*T*D-1];
    wire [15:0] base,kv_word;
    wire ready,done,load;
    wire [L-1:0] q_en;
    wire [16*L-1:0] q_tag,q_word;
    reg [C*64-1:0] k_in,v_in;
    reg [H*L*64-1:0] q_in;
    wire [H-1:0] out_valid;
    wire [H*16-1:0] out_index;
    wire [H*D*64-1:0] out_bits;
    kv64_array #(.H(H),.C(C),.P(P),.L(L),.UPPER(U),.HOP(`KSTEP)) dut(
        clk,reset,start,causal[0],decode[0],enable,ready,done,base,
        load,kv_word,k_in,v_in,q_en,q_tag,q_word,q_in,out_valid,out_index,out_bits);

    integer t,wall,fd,h,c,l,j,addr;
    reg [31:0] rng;
    genvar r,k;
    generate for(r=0;r<H;r=r+1) begin: monitor
        for(k=0;k<C;k=k+1) begin: site
            wire [15:0] rid=dut.row[r].id[k+1];
            always @(posedge clk) if(enable && !reset && detail) begin
                if(dut.row[r].col[k].pe.dot_valid)
                    $fdisplay(fd,"D %0d %0d %0d %0d %h",t,r,dut.row[r].col[k].pe.dot_tag,
                              base+k,dut.row[r].col[k].pe.dot_score);
                if(dut.row[r].state_valid[k+1])
                    $fdisplay(fd,"S %0d %0d %0d %0d %h",t,r,rid,base+k,dut.row[r].state[k+1]);
            end
        end
        always @(posedge clk) if(enable && !reset) begin
            if(dut.row[r].col[0].pe.fire)
                $fdisplay(fd,"I %0d %0d %0d %0d %h",t,r,dut.row[r].restore[0],base,
                          dut.row[r].state[0]);
            if(dut.row[r].state_valid[C])
                $fdisplay(fd,"E %0d %0d %0d %0d %h",t,r,dut.row[r].id[C],base,dut.row[r].state[C]);
            if(out_valid[r])
                $fdisplay(fd,"O %0d %0d %0d %0d %h",t,r,out_index[r*16+:16],base,out_bits[r*D*64+:D*64]);
        end
    end endgenerate

    always #5 clk=~clk;
    initial begin
        if(!$value$plusargs("causal=%d",causal) || !$value$plusargs("decode=%d",decode) ||
           !$value$plusargs("pauses=%d",pauses) || !$value$plusargs("detail=%d",detail) ||
           !$value$plusargs("repeats=%d",repeat_count)) $fatal(1,"configuration");
        fd=$fopen("events.txt","w");
        $readmemh("k.hex",km); $readmemh("v.hex",vm); $readmemh("q.hex",qm);
        rng=32'hbb12e9fe;
        repeat(3) @(negedge clk);
        reset=0;
        for(j=0;j<repeat_count;j=j+1) begin
            if(!ready) $fatal(1,"failed to return to idle");
            enable=1; start=1;
            @(negedge clk); start=0;
            t=0; wall=0;
            while(!done) begin
                rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
                enable=!pauses || rng[1:0]!=0;
                k_in='x; v_in='x; q_in='x;
                if(load) begin
                    for(c=0;c<C;c=c+1) begin
                        addr=(base+c)*D+kv_word;
                        k_in[c*64+:64]=km[addr]; v_in[c*64+:64]=vm[addr];
                    end
                    if(enable) $fdisplay(fd,"K %0d %0d %0d",t,base,kv_word);
                end
                for(l=0;l<L;l=l+1) if(q_en[l]) begin
                    for(h=0;h<H;h=h+1) begin
                        addr=(h*T+q_tag[16*l+:16])*D+q_word[l*16+:16];
                        q_in[(h*L+l)*64+:64]=qm[addr];
                    end
                    if(enable && q_word[l*16+:16]==0)
                        $fdisplay(fd,"Q %0d %0d %0d %0d",t,base,q_tag[16*l+:16],l);
                end
                @(negedge clk);
                t=t+enable; wall=wall+1;
                if(wall>1000000) $fatal(1,"timeout");
            end
            $fdisplay(fd,"F %0d %0d",t,wall);
            enable=1;
            @(negedge clk);
        end
        $fclose(fd);
        $finish;
    end
endmodule
