`timescale 1ns/1ps
module tb_systolic_scores #(parameter H=2,C=2);
    localparam N=H*C;
    reg clk=0,reset=1,in_valid=0;
    reg [15:0] q_index,key_base;
    reg [16*H-1:0] q_in;
    reg [16*C-1:0] k_in;
    wire [N-1:0] score_valid;
    wire [32*N-1:0] score;
    wire [16*N-1:0] score_q,score_k;
    reg [N-1:0] want_valid;
    reg [32*N-1:0] want_score;
    reg [16*N-1:0] want_q,want_k;
    integer f,status,t,count,checked,j,d;
    reg [H+C-1:0] history;
    reg [16*H-1:0] qhistory[0:H+C-1];
    reg [16*C-1:0] khistory[0:H+C-1];
    systolic_scores #(.H(H),.C(C)) dut(.*);
    always #5 clk=~clk;

    // Inspect each incoming link on every beat, independently of scores.
    genvar h,c;
    generate for (h=0;h<H;h=h+1) begin : north_south
        for (c=0;c<C;c=c+1) begin : west_east
            localparam D=h+c;
            wire valid;
            wire [15:0] qref,kref;
            if (D==0) begin
                assign valid=in_valid;
                assign qref=q_in[16*h+:16];
                assign kref=k_in[16*c+:16];
            end else begin
                assign valid=history[D-1];
                assign qref=qhistory[D-1][16*h+:16];
                assign kref=khistory[D-1][16*c+:16];
            end
            always @(posedge clk) if(!reset) begin
                if(dut.rows[h].column[c].q[34]!==valid ||
                   dut.rows[h].column[c].k[32]!==valid)
                    $fatal(1,"valid skew t=%0d h=%0d c=%0d",t,h,c);
                if(valid && (dut.rows[h].column[c].q[15:0]!==qref ||
                             dut.rows[h].column[c].k[15:0]!==kref))
                    $fatal(1,"operand skew t=%0d h=%0d c=%0d",t,h,c);
            end
        end
    end endgenerate
    always @(posedge clk) begin
        if(reset) history<=0;
        else begin
            history<=(history<<1)|in_valid;
            qhistory[0]<=q_in;
            khistory[0]<=k_in;
            for(d=1;d<H+C;d=d+1) begin
                qhistory[d]<=qhistory[d-1];
                khistory[d]<=khistory[d-1];
            end
        end
    end
    initial begin
        f=$fopen("stimulus.txt","r");
        if(!f || $fscanf(f,"%d",count)!=1) $fatal(1,"vector file");
        checked=0;
        for(t=0;t<count;t=t+1) begin
            @(negedge clk);
            status=$fscanf(f,"%d %d %h %h %h %h %h %h %h %h",reset,in_valid,
                            q_index,key_base,q_in,k_in,want_valid,want_q,want_k,want_score);
            if(status!=10) $fatal(1,"short vector");
            @(posedge clk);
            if(!reset && score_valid!==want_valid)
                $fatal(1,"t=%0d valid=%h expected=%h",t,score_valid,want_valid);
            for(j=0;j<N;j=j+1) if(!reset && want_valid[j]) begin
                if(score_q[16*j+:16]!==want_q[16*j+:16] ||
                   score_k[16*j+:16]!==want_k[16*j+:16] ||
                   score[32*j+:32]!==want_score[32*j+:32])
                    $fatal(1,"event t=%0d j=%0d Q=%0d K=%0d value=%h wanted=%h",t,j,
                           score_q[16*j+:16],score_k[16*j+:16],score[32*j+:32],want_score[32*j+:32]);
                checked=checked+1;
            end
            #1;
        end
        $display("PASS %0d tagged scores H=%0d C=%0d cycles=%0d",checked,H,C,count);
        $finish;
    end
endmodule
