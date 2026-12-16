`timescale 1ns/1ps
// One serial output, ordered by completion then ascending DMA address.
// Inside a burst the state words run in descending query order. Each
// release pulse announces a new tier of ready columns at the active edge.
module stagger_drain #(parameter C=8,K=4,CW=$clog2(C)) (
    input wire clk,reset,early,middle,late,ready,
    output wire valid,meta,last,finish,
    output wire [CW-1:0] position,
    output wire [15:0] index,
    output reg [4:0] word
);
    localparam Q=(C/(2*K))*K, R=C-2*Q, UNIT=K<4 ? K : 4;
    reg [CW:0] available,rank;
    reg header;
    wire [CW-1:0] order[0:C-1],assignment[0:C-1];
    genvar j;
    generate
        if(C<2*K || (K>2 && K%4!=0)) begin : invalid
            unsupported_stagger_permutation bad();
        end
        for(j=0;j<C;j=j+1) begin : map
            localparam BYPASS=j>=2*Q, LOW=(j/K)%2==0;
            localparam ID=BYPASS ? j : (LOW ? j+K : j-K);
            localparam BASE=BYPASS ? Q : (LOW ? 0 : Q+R);
            localparam SIZE=BYPASS ? R : Q;
            localparam INTRA=BYPASS ? j-2*Q : (j/(2*K))*K+j%K;
            localparam LIMIT=(INTRA/UNIT+1)*UNIT;
            localparam TARGET=BASE+SIZE-(LIMIT>SIZE ? SIZE : LIMIT)+INTRA%UNIT;
            assign order[TARGET]=j;
            assign assignment[j]=ID;
        end
    endgenerate
    assign position=order[rank[CW-1:0]];
    assign index=2*C-1-assignment[position];
    assign valid=!reset && rank<available;
    assign meta=valid && header;
    assign last=valid && !header && (&word);
    assign finish=last && ready && rank==C-1;
    always @(posedge clk) begin
        if(reset) begin available<=0; rank<=0; header<=1; word<=0; end
        else begin
            if(early) available<=Q;
            if(middle) available<=Q+R;
            if(late) available<=C;
            if(valid && ready) begin
                if(header) header<=0;
                else begin
                    word<=word+1'b1;
                    if(&word) begin header<=1; rank<=rank+1'b1; end
                end
            end
        end
    end
endmodule
