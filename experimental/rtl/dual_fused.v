// Two two-query broadcast groups on one eight-key cache. One 1RW macro
// per token per K/V, one fill port, one Q port, one output. Fixed shape.
module dual_fused #(parameter W=4,F=4,H=1,C=4,N=8,K=2) (
    input wire clk,reset,start_valid,
    output wire start_ready,
    input wire [15:0] n_tokens,
    input wire kv_valid,
    output wire kv_ready,
    input wire [16*F-1:0] k_in,v_in,
    input wire q_valid,
    output wire q_ready,
    output wire [15:0] q_index,
    input wire [16*W*H-1:0] q_in,
    output wire out_valid,
    input wire out_ready,
    output wire out_meta,out_last,
    output wire [15:0] out_index,
    output wire [32*H-1:0] out_m,out_l,
    output wire [128*H-1:0] out_u,
    output reg done
);
    reg busy;
    reg [8:0] filled,loaded;
    reg [3:0] emitted;
    reg [5:0] word;
    reg [3:0] released;
    reg [7:0] pending;
    wire [3:0] start_ok,qk,uv,done_pe,active,first;
    wire [31:0] maxima[0:3],sums[0:3];
    wire [127:0] values[0:3];
    wire [1:0] priming,launch,working,finished;
    wire [3:0] slot[0:1];
    wire [1:0] aged;
    wire [2:0] key[0:1],request_key[0:1];
    wire [1:0] take_q,take_uv,read_k,read_v;
    wire [4:0] rq[0:1],ru[0:1],k_addr[0:1],v_addr[0:1];
    wire [63:0] rd_k[0:7],rd_v[0:7];
    wire [63:0] k[0:1],v[0:1];
    // Physical pairs 0,1 serve [0,1] then [6,7]. Pairs 2,3 serve
    // [2,3] then [4,5]. Loading the new Q is safe after the last
    // old Q dot-product beat because W=4 has a dedicated Q bank.
    wire [1:0] q_col=loaded[6:5];
    assign q_index=loaded[7] ? {13'd0,1'b1,!loaded[6],loaded[5]} :
                               {14'd0,q_col};
    // Finish in order 0,1,2,3,6,4,7,5. Keep the output stable on stalls.
    wire [1:0] out_col=emitted[2] ? {emitted[0],emitted[1]} : emitted[1:0];
    assign out_index=emitted[2] ? {13'd0,1'b1,!out_col[1],out_col[0]} :
                                 {14'd0,out_col};
    assign start_ready=!reset && !busy && (!start_valid || n_tokens==8);
    assign kv_ready=!reset && busy && !filled[8];
    assign q_ready=!reset && busy && !loaded[8] && (!loaded[7] || released[q_col]);
    assign out_valid=!reset && busy && pending[out_index[2:0]];
    assign out_meta=out_valid && word==0;
    assign out_last=out_valid && word==32;
    assign out_m=maxima[out_col];
    assign out_l=sums[out_col];
    assign out_u=word==0 ? 0 : values[out_col];
    wire write=kv_valid && kv_ready;
    wire load_q=q_valid && q_ready;
    // A cache read for K0 can coincide with the final Q bank write.
    wire [8:0] resident=loaded+load_q;
    wire retire=out_last && out_ready;
    wire extract=out_valid && ((word==0 && out_ready) || (word!=0 && !retire));
    wire [4:0] extract_word=word-1'b1+out_ready;
    wire [3:0] retired=emitted+retire;

    genvar b,g,c;
    generate
        if(W!=4 || F!=4 || H!=1 || C!=4 || K!=2 || N!=8) begin : invalid
            unsupported_dual_configuration bad();
        end
        for(g=0;g<2;g=g+1) begin : grp
            localparam TURN=g==0 ? 2 : 4;
            localparam WAIT=0,START=1,RUN=2,STOP=3;
            reg [1:0] phase;
            reg [3:0] pos;
            reg [6:0] age;
            reg [4:0] iq,iu;
            reg capture_v;
            reg [63:0] kb,vb;
            assign slot[g]=pos;
            assign working[g]=phase==RUN;
            assign aged[g]=age>=63;
            assign launch[g]=busy && phase==START && (&start_ok[g*2+:2]);
            assign finished[g]=phase==RUN && done_pe[g*2+1];
            assign take_q[g]=phase==RUN && qk[g*2+1];
            assign take_uv[g]=phase==RUN && uv[g*2+1];
            // 15 is the prelaunch sentinel. Prime the next bank on
            // the same edge as a completed key whenever possible.
            wire [3:0] next=pos+1'b1;
            wire [2:0] target=next>=TURN ? next-TURN : next;
            wire q_resident=next>=TURN ? resident>=(g==0 ? 192 : 256) :
                                            resident>=(g==0 ? 64 : 128);
            // A may lead B by one slot. During the two common prefix
            // keys B trails A by >=64 clocks, clearing both read trains.
            // At every other permitted phase relation the tokens differ.
            wire safe;
            if(g==0) assign safe=next==0 || (slot[1]!=15 && slot[1]>=pos);
            else assign safe=slot[0]!=15 && slot[0]>=next && (next>=2 || aged[0]);
            assign priming[g]=busy && (phase==WAIT || finished[g]) && next<10 &&
                              safe && q_resident && filled[8:5]>target;
            assign key[g]=pos>=TURN ? pos-TURN : pos;
            assign request_key[g]=priming[g] ? target : key[g];
            assign rq[g]=iq;
            assign ru[g]=iu;
            // First U/V at launch+48. Read V0 at +46 so all V reads
            // lie in [+46,+108], shorter than the common-key skew.
            wire start_v=working[g] && age==46;
            wire step_k=launch[g] || (take_q[g] && !(&iq));
            assign read_k[g]=priming[g] || launch[g] || (take_q[g] && iq<30);
            assign read_v[g]=start_v || (take_uv[g] && !(&iu));
            assign k_addr[g]=priming[g] ? 0 : (launch[g] ? 1 : iq+2);
            assign v_addr[g]=start_v ? 0 : iu+1'b1;
            assign k[g]=kb;
            assign v[g]=vb;
            always @(posedge clk) begin
                if(reset || !busy) begin
                    pos<=15; phase<=WAIT; age<=0; iq<=0; iu<=0; capture_v<=0;
                end else begin
                    if(priming[g]) begin
                        pos<=next; phase<=START; age<=0;
                    end else begin
                        if(launch[g]) phase<=RUN;
                        if(finished[g]) phase<=pos==9 ? STOP : WAIT;
                        if((launch[g] || phase==RUN) && age<63) age<=age+1'b1;
                    end
                    if(take_q[g]) iq<=iq+1'b1;
                    if(take_uv[g]) iu<=iu+1'b1;
                    if(step_k) kb<=rd_k[key[g]];
                    capture_v<=read_v[g];
                    if(capture_v) vb<=rd_v[key[g]];
                end
            end
        end
        for(b=0;b<8;b=b+1) begin : token
            wire wr=write && filled[7:5]==b;
            wire ka=read_k[0] && request_key[0]==b;
            wire kb=read_k[1] && request_key[1]==b;
            wire va=read_v[0] && key[0]==b;
            wire vb=read_v[1] && key[1]==b;
            fakeram45_32x64 keys(.clk(clk),.ce_in(!reset && (wr||ka||kb)),.we_in(wr),
                .addr_in(wr ? filled[4:0] : ka ? k_addr[0] : k_addr[1]),
                .wd_in(k_in),.w_mask_in(~64'd0),.rd_out(rd_k[b]));
            fakeram45_32x64 vals(.clk(clk),.ce_in(!reset && (wr||va||vb)),.we_in(wr),
                .addr_in(wr ? filled[4:0] : va ? v_addr[0] : v_addr[1]),
                .wd_in(v_in),.w_mask_in(~64'd0),.rd_out(rd_v[b]));
        end
        for(c=0;c<4;c=c+1) begin : column
            localparam G=c/2, T=G==0 ? 2 : 4;
            wire [3:0] s=slot[G];
            wire second=s>=T;
            assign active[c]=second ? s<=8+(c%2) : s<=c;
            assign first[c]=s==0 || s==T;
            // Permit the successor's dot product during output. The
            // previous m/l/U must survive an arbitrarily stalled consumer.
            // First-key UV has no dependency on prior U. Suppress its
            // handshake until both rows in this group have been released.
            wire allow_uv=s!=T || retired>=(G==0 ? 2 : 4);
            cluster_fused_pe #(.W(W)) pe(.clk(clk),.reset(reset),.allow_uv(allow_uv),
                .q_write(load_q && q_col==c),.q_addr(loaded[4:0]),.q_in(q_in),
                .launch(launch[G] && active[c]),.active(active[c]),.first(first[c]),
                .k(k[G]),.v(v[G]),.extract(extract && out_col==c),
                .extract_word(extract_word),.start_ready(start_ok[c]),.qk_ready(qk[c]),
                .uv_ready(uv[c]),.done_valid(done_pe[c]),
                .m(maxima[c]),.l(sums[c]),.u(values[c]));
        end
    endgenerate

    always @(posedge clk) begin
        done<=0;
        if(reset || !busy) begin
            busy<=!reset && start_valid && start_ready;
            filled<=0; loaded<=0; emitted<=0; word<=0; released<=0; pending<=0;
        end else begin
            if(write) filled<=filled+1'b1;
            if(load_q) loaded<=loaded+1'b1;
            if(take_q[0] && (&rq[0]) && slot[0]<2) released[slot[0][0]]<=1;
            if(take_q[1] && (&rq[1]) && (slot[1]==2 || slot[1]==3))
                released[{1'b1,slot[1][0]}]<=1;
            if(finished[0]) case(slot[0])
                0: pending[0]<=1;
                1: pending[1]<=1;
                8: pending[6]<=1;
                9: pending[7]<=1;
                default: ;
            endcase
            if(finished[1]) case(slot[1])
                2: pending[2]<=1;
                3: pending[3]<=1;
                8: pending[4]<=1;
                9: pending[5]<=1;
                default: ;
            endcase
            if(out_valid && out_ready) begin
                if(out_last) begin
                    word<=0; emitted<=retired;
                    if(emitted==7) begin done<=1; busy<=0; end
                end else word<=word+1'b1;
            end
        end
    end
endmodule
