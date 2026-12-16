// Broadcast each slot to H lockstep heads in the dual16 schedule. Endpoints are balanced at 36
// slots per group, the lower bound for two groups of two aligned rows.
// A runs [2,6,12,16] and B runs [4,8,10,14] (exclusive endpoints).
module compact_dual_h4 #(parameter W=4,F=4,H=4,C=4,N=16,K=2) (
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
    reg [9:0] filled,loaded;
    reg [4:0] emitted;
    reg [5:0] word;
    reg [15:0] released;
    reg [15:0] pending;
    wire [3:0] start_ok,qk,uv,done_pe,active,first;
    wire [32*H-1:0] maxima[0:3],sums[0:3];
    wire [128*H-1:0] values[0:3];
    wire [1:0] priming,launch,working,finished;
    wire [5:0] slot[0:1];
    wire [1:0] aged;
    wire [3:0] key[0:1],request_key[0:1];
    wire [1:0] take_q,take_uv,read_k,read_v;
    wire [4:0] rq[0:1],ru[0:1],k_addr[0:1],v_addr[0:1];
    wire [63:0] rd_k[0:15],rd_v[0:15];
    wire [63:0] k[0:1],v[0:1];
    // Input order 0..7, 10,11,8,9,14,15,12,13. Finish in input
    // order except that the last two pairs retire interleaved.
    wire [1:0] q_col=loaded[6:5];
    assign q_index=loaded[8:5] ^ (loaded[8] ? 4'd2 : 4'd0);
    wire interleave=emitted[3:2]==3;
    wire [1:0] out_col=interleave ? {emitted[0],emitted[1]} : emitted[1:0];
    assign out_index=interleave ? {2'b11,!emitted[0],emitted[1]} :
                               emitted[3:0] ^ (emitted[3] ? 4'd2 : 4'd0);
    assign start_ready=!reset && !busy && (!start_valid || n_tokens==16);
    assign kv_ready=!reset && busy && !filled[9];
    assign q_ready=!reset && busy && !loaded[9] && released[loaded[8:5]];
    assign out_valid=!reset && busy && pending[emitted[3:0]];
    assign out_meta=out_valid && word==0;
    assign out_last=out_valid && word==32;
    assign out_m=maxima[out_col];
    assign out_l=sums[out_col];
    assign out_u=word==0 ? 0 : values[out_col];
    wire write=kv_valid && kv_ready;
    wire load_q=q_valid && q_ready;
    // A cache read for K0 can coincide with the final Q bank write.
    wire [9:0] resident=loaded+load_q;
    wire retire=out_last && out_ready;
    wire extract=out_valid && ((word==0 && out_ready) || (word!=0 && !retire));
    wire [4:0] extract_word=word-1'b1+out_ready;
    wire [4:0] retired=emitted+retire;

    genvar b,g,c,h;
    generate
        if(W!=4 || F!=4 || H<1 || C!=4 || K!=2 || N!=16) begin : invalid
            unsupported_dual_configuration bad();
        end
        for(g=0;g<2;g=g+1) begin : grp
            localparam T1=g==0 ? 2 : 4, T2=g==0 ? 8 : 12, T3=g==0 ? 20 : 22;
            localparam WAIT=0,START=1,RUN=2,STOP=3;
            reg [1:0] phase;
            reg [5:0] pos;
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
            // Position 63 is the prelaunch sentinel.
            wire [5:0] next=pos+1'b1;
            wire [3:0] target=next>=T3 ? next-T3 : next>=T2 ? next-T2 :
                              next>=T1 ? next-T1 : next;
            wire q_resident=resident>=((g+1)*64 +
                    (next>=T3 ? 384 : next>=T2 ? 256 : next>=T1 ? 128 : 0));
            // A may lead B by one slot. During the two common prefix
            // keys B trails A by >=64 clocks, clearing both read trains.
            // At every other permitted phase relation the tokens differ.
            wire safe;
            if(g==0) assign safe=next==0 || (slot[1]!=63 && slot[1]>=pos);
            else assign safe=slot[0]!=63 && slot[0]>=next && (next>=2 || aged[0]);
            assign priming[g]=busy && (phase==WAIT || finished[g]) && next<36 &&
                              safe && q_resident && filled[9:5]>target;
            assign key[g]=pos>=T3 ? pos-T3 : pos>=T2 ? pos-T2 : pos>=T1 ? pos-T1 : pos;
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
                    pos<=63; phase<=WAIT; age<=0; iq<=0; iu<=0; capture_v<=0;
                end else begin
                    if(priming[g]) begin
                        pos<=next; phase<=START; age<=0;
                    end else begin
                        if(launch[g]) phase<=RUN;
                        if(finished[g]) phase<=pos==35 ? STOP : WAIT;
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
        for(b=0;b<16;b=b+1) begin : token
            wire wr=write && filled[8:5]==b;
            wire ka=read_k[0] && request_key[0]==b;
            wire kb=read_k[1] && request_key[1]==b;
            wire va=read_v[0] && key[0]==b;
            wire vb=read_v[1] && key[1]==b;
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset && ((ka && kb) || (va && vb) ||
                (wr && (ka || kb || va || vb)))) $fatal(1,"1RW dual collision");
`endif
            fakeram45_32x64 keys(.clk(clk),.ce_in(!reset && (wr||ka||kb)),.we_in(wr),
                .addr_in(wr ? filled[4:0] : ka ? k_addr[0] : k_addr[1]),
                .wd_in(k_in),.w_mask_in(~64'd0),.rd_out(rd_k[b]));
            fakeram45_32x64 vals(.clk(clk),.ce_in(!reset && (wr||va||vb)),.we_in(wr),
                .addr_in(wr ? filled[4:0] : va ? v_addr[0] : v_addr[1]),
                .wd_in(v_in),.w_mask_in(~64'd0),.rd_out(rd_v[b]));
        end
        for(c=0;c<4;c=c+1) begin : column
            localparam G=c/2, T1=G==0 ? 2 : 4, T2=G==0 ? 8 : 12, T3=G==0 ? 20 : 22;
            wire [5:0] s=slot[G];
            assign active[c]=c%2==1 || (s!=T1-1 && s!=T2-1 && s!=T3-1 && s!=35);
            assign first[c]=s==0 || s==T1 || s==T2 || s==T3;
            wire allow_uv=(s!=T1 || retired>=2+G*2) &&
                          (s!=T2 || retired>=6+G*2) && (s!=T3 || retired>=10+G*2);
            wire [H-1:0] ok_head,qk_head,uv_head,done_head;
            assign start_ok[c]=&ok_head;
            assign qk[c]=&qk_head;
            assign uv[c]=&uv_head;
            assign done_pe[c]=&done_head;
            for(h=0;h<H;h=h+1) begin : head
                cluster_fused_pe #(.W(W)) pe(.clk(clk),.reset(reset),.allow_uv(allow_uv),
                    .q_write(load_q && q_col==c),.q_addr(loaded[4:0]),.q_in(q_in[16*W*h+:16*W]),
                    .launch(launch[G] && active[c]),.active(active[c]),.first(first[c]),
                    .k(k[G]),.v(v[G]),.extract(extract && out_col==c),
                    .extract_word(extract_word),.start_ready(ok_head[h]),.qk_ready(qk_head[h]),
                    .uv_ready(uv_head[h]),.done_valid(done_head[h]),
                    .m(maxima[c][32*h+:32]),.l(sums[c][32*h+:32]),.u(values[c][128*h+:128]));
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset && busy && working[G]) begin
                    if(qk_head[h] !== (take_q[G] && active[c]) ||
                       uv_head[h] !== (take_uv[G] && active[c]) ||
                       done_head[h] !== (finished[G] && active[c]))
                        $fatal(1,"dual lockstep violation");
                    if(load_q && q_col==c && qk_head[h]) $fatal(1,"early replacement");
                    if(extract && out_col==c && active[c] && (!first[c] || uv_head[h]))
                        $fatal(1,"unsafe extraction");
                end
`endif
            end
        end
    endgenerate

    always @(posedge clk) begin
        done<=0;
        if(reset || !busy) begin
            busy<=!reset && start_valid && start_ready;
            filled<=0; loaded<=0; emitted<=0; word<=0; released<=15; pending<=0;
        end else begin
            if(write) filled<=filled+1'b1;
            if(load_q) loaded<=loaded+1'b1;
            if(take_q[0] && (&rq[0])) case(slot[0])
                0,1: released[{3'd2,slot[0][0]}]<=1;
                6,7: released[{3'd4,slot[0][0]}]<=1;
                18,19: released[{3'd6,slot[0][0]}]<=1;
                default: ;
            endcase
            if(take_q[1] && (&rq[1])) case(slot[1])
                2,3: released[{3'd3,slot[1][0]}]<=1;
                10,11: released[{3'd5,slot[1][0]}]<=1;
                20,21: released[{3'd7,slot[1][0]}]<=1;
                default: ;
            endcase
            if(finished[0]) case(slot[0])
                0,1: pending[{3'd0,slot[0][0]}]<=1;
                6,7: pending[{3'd2,slot[0][0]}]<=1;
                18,19: pending[{3'd4,slot[0][0]}]<=1;
                34: pending[12]<=1;
                35: pending[14]<=1;
                default: ;
            endcase
            if(finished[1]) case(slot[1])
                2,3: pending[{3'd1,slot[1][0]}]<=1;
                10,11: pending[{3'd3,slot[1][0]}]<=1;
                20,21: pending[{3'd5,slot[1][0]}]<=1;
                34: pending[13]<=1;
                35: pending[15]<=1;
                default: ;
            endcase
            if(out_valid && out_ready) begin
                if(out_last) begin
                    word<=0; emitted<=retired;
                    if(emitted==15) begin done<=1; busy<=0; end
                end else word<=word+1'b1;
            end
        end
    end
endmodule
