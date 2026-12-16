`timescale 1ns/1ps
module tb_interleaved_scores #(parameter H=2,C=2,L=2);
    localparam N=H*C;
    reg clk=0,reset=1;
    reg [L-1:0] in_valid=0;
    reg [16*L-1:0] q_index,key_base;
    reg [16*H*L-1:0] q_in;
    reg [16*C*L-1:0] k_in;
    wire [N-1:0] score_valid;
    wire [32*N-1:0] score;
    wire [16*N-1:0] score_q,score_k;
    reg [N-1:0] valid_ref;
    reg [32*N-1:0] score_ref;
    reg [16*N-1:0] q_ref,k_ref;
    reg [L*N-1:0] lane_ref;
    wire [L*N-1:0] lane_seen;
    integer t,f,rows,status,checked,peak_cycles,diverse;
    integer lane_count,j,i;
    interleaved_scores #(.H(H),.C(C),.L(L)) dut(.*);
    genvar l;
    generate for(l=0;l<L;l=l+1) begin : inspect
        assign lane_seen[l*N+:N] = dut.lane_valid[l];
    end endgenerate
    always #5 clk=~clk;

    initial begin
        if ($test$plusargs("collision")) begin
            // Deliberately present two complete dots on the same phase.
            // Only the DUT's same-cell assertion should terminate this run.
            @(negedge clk);
            reset=0; in_valid=3; q_in=0; k_in=0; q_index=0; key_base=0;
            repeat(128) @(negedge clk);
            in_valid=0;
            repeat(H+C+6) @(negedge clk);
            $fatal(1,"collision was not detected");
        end else begin
            f=$fopen("vectors.txt","r");
            if (!f || $fscanf(f,"%d",rows)!=1) $fatal(1,"missing vectors");
            checked=0; peak_cycles=0; diverse=0;
            for (t=0;t<rows;t=t+1) begin
                @(negedge clk);
                status=$fscanf(f,"%d %h %h %h %h %h %h %h %h %h %h",reset,in_valid,
                        q_index,key_base,q_in,k_in,valid_ref,q_ref,k_ref,score_ref,lane_ref);
                if (status!=11) $fatal(1,"short vector at %0d",t);
                @(posedge clk);
                if (!reset) begin
                    if (&in_valid) peak_cycles=peak_cycles+1;
                    if (score_valid!==valid_ref || lane_seen!==lane_ref)
                        $fatal(1,"t=%0d lane events=%h expected=%h",t,lane_seen,lane_ref);
                    lane_count=0;
                    for (i=0;i<L;i=i+1)
                        if (|lane_seen[i*N+:N]) lane_count=lane_count+1;
                    if (lane_count>1) diverse=diverse+1;
                    for (j=0;j<N;j=j+1) if (valid_ref[j]) begin
                        if (score[32*j+:32]!==score_ref[32*j+:32] ||
                            score_q[16*j+:16]!==q_ref[16*j+:16] ||
                            score_k[16*j+:16]!==k_ref[16*j+:16])
                            $fatal(1,"t=%0d j=%0d q=%d k=%d score=%h ref=%h",
                                t,j,score_q[16*j+:16],score_k[16*j+:16],
                                score[32*j+:32],score_ref[32*j+:32]);
                        checked=checked+1;
                    end
                end
                #1;
            end
            if (!peak_cycles || (L>1 && !diverse)) $fatal(1,"insufficient overlap");
            $display("PASS H=%0d C=%0d L=%0d scores=%0d full_input=%0d mixed_events=%0d",
                     H,C,L,checked,peak_cycles,diverse);
            $finish;
        end
    end
endmodule
