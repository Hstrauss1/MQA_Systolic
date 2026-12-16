`timescale 1ns/1ps
// Fixed-length two-tile experiment. The second tile loads in descending
// query order. Its K and V travel one registered hop per slot. A late
// consumer can delay the next slot, never an in-flight arithmetic beat.
module cached_pair #(parameter W=4,H=1,C=4,N=2*C,F=W,RELAY_SRAM=0) (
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
    localparam IDLE=0,FILL=1,INITIAL_Q=2,PRIME=3,START_KEY=4,RUN=5,WAIT_IO=6,FINAL=7;
    localparam QUIET=0,HEADER=1,EMIT=2,LOAD=3;
    localparam LINES=128/F, AW=$clog2(N*LINES), A=$clog2(128/W);
    localparam SW=$clog2(N+2), CW=$clog2(C);
    reg [2:0] phase;
    reg [1:0] io;
    reg [SW-1:0] slot;
    reg [CW-1:0] position;
    reg [AW-1:0] fill_addr;
    reg [A-1:0] q_addr,rq,ru;
    reg [4:0] out_word;
    wire [H*C-1:0] can_start,qk,uv,done_pe;
    wire [16*W-1:0] k [0:C-1],v [0:C-1];
    wire [32*H-1:0] maxima [0:C-1],sums [0:C-1];
    wire [128*H-1:0] values [0:C-1];

    assign start_ready=!reset && phase==IDLE && (!start_valid || n_tokens==N);
    assign kv_ready=!reset && phase==FILL;
    assign q_ready=!reset && io==LOAD;
    assign q_index=phase==INITIAL_Q ? position : N-1-position;
    assign out_valid=!reset && (io==HEADER || io==EMIT);
    assign out_meta=out_valid && io==HEADER;
    assign out_last=out_valid && io==EMIT && (&out_word);
    assign out_index=phase==FINAL ? N-1-position : position;
    assign out_m=maxima[position];
    assign out_l=sums[position];
    assign out_u=io==EMIT ? values[position] : 0;

    wire kv_write=kv_ready && kv_valid;
    wire q_write=q_ready && q_valid;
    wire launch=phase==START_KEY && (&can_start);
    wire key_done=phase==RUN && (|done_pe);
    wire advance=(key_done || phase==WAIT_IO) && io==QUIET && slot<N+1;
    wire prime=phase==PRIME || advance;
    wire [SW-1:0] fetch_slot=advance ? slot+1'b1 : slot;
    wire take_q=phase==RUN && (|qk);
    wire take_uv=phase==RUN && (|uv);
    wire extract=out_valid && ((io==HEADER && out_ready) ||
                 (io==EMIT && !(out_last && out_ready)));
    wire [4:0] extract_word=io==HEADER ? 0 : out_word+out_ready;

    // Concurrent prefix key t and injected key t-2 always have opposite
    // bit 1. Removing that bit gives the compact address inside each bank.
    // A prime for the next slot may happen on the current done edge.
    wire [SW-1:0] fill_token=fill_addr/LINES;
    wire [SW-1:0] injected=fetch_slot-2;
    wire [16*W-1:0] bank_k[0:1],bank_v[0:1];
    wire [16*W-1:0] relay_k[0:C-1],relay_v[0:C-1];
    assign relay_k[0]=bank_k[!slot[1]];
    assign relay_v[0]=bank_v[!slot[1]];
    genvar b,c,h;
    generate
        if((W!=4 && W!=8) || N!=2*C || N>65534 || C<2 || H<1 ||
           F<W || F>64 || (128%F)!=0) begin : invalid
            unsupported_pair_configuration bad();
        end
        for(b=0;b<2;b=b+1) begin : source
            localparam NT=(N/4)*2+(b==0 ? N%4 : 0), BA=$clog2(NT*LINES);
            wire prefix=fetch_slot<C && fetch_slot[1]==b;
            wire wave=fetch_slot>=2 && fetch_slot[1]!=b;
            wire needed=prefix || wave;
            wire [SW-1:0] token=prefix ? fetch_slot : injected;
            wire [15:0] local_key=(token/4)*2+token[0];
            wire [BA-1:0] local_fill=((fill_token/4)*2+fill_token[0])*LINES+fill_addr%LINES;
            cached_broadcast #(.W(W),.N(NT),.F(F)) broadcast(
                .clk(clk),.reset(reset),.kv_write(kv_write && fill_token[1]==b),
                .kv_addr(local_fill),.k_in(k_in),.v_in(v_in),
                .prime(prime && needed),.launch(launch && needed),
                .take_q(take_q && needed),.take_uv(take_uv && needed),
                .key_index(local_key),.k(bank_k[b]),.v(bank_v[b]));
        end
        for(c=0;c<C;c=c+1) begin : column
            wire active=slot!=c+1;
            wire reverse=slot>=c+2;
            wire first=slot==0 || slot==c+2;
            assign k[c]=reverse ? relay_k[c] : bank_k[slot[1]];
            assign v[c]=reverse ? relay_v[c] : bank_v[slot[1]];
            if(c<C-1 && RELAY_SRAM) begin : synchronous_relay
                cached_relay #(.W(W)) hop(
                    .clk(clk),.reset(reset),.launch(launch),.take_q(take_q),.take_uv(take_uv),
                    .source_valid(reverse),.sink_valid(slot>=c+3),.rq(rq),.ru(ru),
                    .new_k(relay_k[c]),.new_v(relay_v[c]),
                    .old_k(relay_k[c+1]),.old_v(relay_v[c+1]));
            end else if(c<C-1) begin : relay
                // Edge-triggered registers implement read-before-overwrite.
                // No requirement for 1RW scratch macros to supply two ports.
                reg [16*W-1:0] old_k [0:128/W-1],old_v [0:128/W-1];
                always @(posedge clk) begin
                    if(take_q && reverse) old_k[rq]<=relay_k[c];
                    if(take_uv && reverse) old_v[ru]<=relay_v[c];
                end
                assign relay_k[c+1]=old_k[rq];
                assign relay_v[c+1]=old_v[ru];
            end
            for(h=0;h<H;h=h+1) begin : head
                localparam J=c*H+h;
                cached_pe #(.W(W)) pe(
                    .clk(clk),.reset(reset),.q_write(q_write && position==c),
                    .q_addr(q_addr),.q_in(q_in[h*16*W+:16*W]),.launch(launch && active),
                    .active(active),.first(first),.k(k[c]),.v(v[c]),
                    .extract(extract && position==c),.extract_word(extract_word),
                    .start_ready(can_start[J]),.qk_ready(qk[J]),
                    .uv_ready(uv[J]),.done_valid(done_pe[J]),
                    .m(maxima[c][h*32+:32]),.l(sums[c][h*32+:32]),
                    .u(values[c][h*128+:128]));
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset && phase==RUN) begin
                    if(qk[J] !== (take_q && active) || uv[J] !== (take_uv && active) ||
                       done_pe[J] !== (key_done && active)) $fatal(1,"pair divergence");
                    if((extract || q_write) && position==c && active)
                        $fatal(1,"turnover on busy PE");
                end
`endif
            end
        end
    endgenerate
    always @(posedge clk) begin
        done<=0;
        if(reset) begin
            phase<=IDLE; io<=QUIET; slot<=0; fill_addr<=0; position<=0;
            q_addr<=0; out_word<=0; rq<=0; ru<=0;
        end else begin
            if(take_q) rq<=rq+1'b1;
            if(take_uv) ru<=ru+1'b1;
            case(phase)
                IDLE: if(start_valid && start_ready) begin
                    position<=0; slot<=0; fill_addr<=0; phase<=FILL;
                end
                FILL: if(kv_write) begin
                    fill_addr<=fill_addr+1'b1;
                    if(fill_addr==N*LINES-1) begin phase<=INITIAL_Q; io<=LOAD; end
                end
                PRIME: phase<=START_KEY;
                START_KEY: if(launch) phase<=RUN;
                RUN,WAIT_IO: begin
                    if(advance) begin
                        slot<=slot+1'b1; phase<=START_KEY;
                        if(slot<C) begin position<=slot; io<=HEADER; end
                    end else if(key_done) begin
                        if(slot==N+1) begin phase<=FINAL; position<=0; io<=HEADER; end
                        else phase<=WAIT_IO;
                    end
                end
                default: ; // INITIAL_Q and FINAL use the IO sequencer below.
            endcase
            case(io)
                LOAD: if(q_write) begin
                    q_addr<=q_addr+1'b1;
                    if(&q_addr) begin
                        if(phase!=INITIAL_Q) io<=QUIET;
                        else if(position==C-1) begin
                            position<=0; phase<=PRIME; io<=QUIET;
                        end else position<=position+1'b1;
                    end
                end
                HEADER: if(out_ready) begin out_word<=0; io<=EMIT; end
                EMIT: if(out_ready) begin
                    out_word<=out_word+1'b1;
                    if(&out_word) begin
                        if(phase!=FINAL) io<=LOAD;
                        else if(position==C-1) begin
                            done<=1; phase<=IDLE; io<=QUIET;
                        end else begin position<=position+1'b1; io<=HEADER; end
                    end
                end
                default: ;
            endcase
        end
    end
endmodule

// A synchronous relay only needs two 1RW stripes, selected by beat parity.
// On beat i it overwrites the consumed word while reading beat i+1 from
// the other stripe. The final K beat is odd and can prefetch V beat 0.
// V returns go through a register because consecutive V takes are 2 clocks apart.
module cached_relay #(parameter W=4,A=$clog2(128/W)) (
    input wire clk,reset,launch,take_q,take_uv,source_valid,sink_valid,
    input wire [A-1:0] rq,ru,
    input wire [16*W-1:0] new_k,new_v,
    output wire [16*W-1:0] old_k,
    output reg [16*W-1:0] old_v
);
    wire write_k=source_valid && take_q;
    wire write_v=source_valid && take_uv;
    wire read_k=sink_valid && (launch || (take_q && !(&rq)));
    wire first_v=take_q && (&rq);
    wire read_v=sink_valid && (first_v || (take_uv && !(&ru)));
    wire [A-1:0] w_idx=write_k ? rq : ru;
    wire [A-1:0] k_idx=launch ? 0 : rq+1'b1;
    wire [A-1:0] v_idx=first_v ? 0 : ru+1'b1;
    wire [A-1:0] r_idx=read_k ? k_idx : v_idx;
    wire [16*W-1:0] data=write_k ? new_k : new_v;
    wire [16*W-1:0] rd[0:1];
    assign old_k=rd[rq[0]];
    reg capture;
    always @(posedge clk) begin
        capture<=!reset && read_v;
        if(capture) old_v<=rd[ru[0]];
    end
    genvar parity,lane;
    generate for(parity=0;parity<2;parity=parity+1) begin : stripe
        wire wr=(write_k || write_v) && w_idx[0]==parity;
        wire re=(read_k || read_v) && r_idx[0]==parity;
        wire [4:0] addr=wr ? {write_v,w_idx[A-1:1]} : {read_v,r_idx[A-1:1]};
        for(lane=0;lane<W/4;lane=lane+1) begin : bank
            fakeram45_32x64 mem(
                .clk(clk),.ce_in(!reset && (wr || re)),.we_in(wr),.addr_in(addr),
                .wd_in(data[64*lane+:64]),.w_mask_in(~64'd0),.rd_out(rd[parity][64*lane+:64]));
        end
`ifdef SRAM_CHECK
        always @(posedge clk) if(!reset && ((wr && re) || (read_k && read_v) || (write_k && write_v)))
            $fatal(1,"relay 1RW collision");
`endif
    end endgenerate
endmodule
