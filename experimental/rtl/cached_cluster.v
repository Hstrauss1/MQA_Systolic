`timescale 1ns/1ps
// The paired controller and two source streams are unchanged. K adjacent
// query columns share a circular set of token banks. Only the last column
// of a cluster forwards its operand. RELAY_SRAM=1 is the supported setting.
module cached_cluster #(parameter W=4,H=1,C=4,N=2*C,F=W,K=2,RELAY_SRAM=1) (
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
    genvar b,c,h,g,j;
    generate
        if((W!=4 && W!=8) || N!=2*C || N>65534 || C<2 || H<1 ||
           F<W || F>64 || (128%F)!=0 || K<2 || K>C || !RELAY_SRAM) begin : invalid
            unsupported_cluster_configuration bad();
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
        for(g=0;g<(C+K-1)/K;g=g+1) begin : cluster
            // Col 0 consumes the injected stream, so group zero stores K-1
            // delayed tokens. Truncate the final group if C is not divisible by K.
            localparam FIRST=g==0 ? 1 : g*K;
            localparam LIMIT=(g+1)*K<C ? (g+1)*K : C;
            localparam DEPTH=LIMIT-FIRST;
            wire [16*W*DEPTH-1:0] keys,vals;
            cluster_window #(.W(W),.D(DEPTH)) window(
                .clk(clk),.reset(reset),.clear(start_valid && start_ready),
                .launch(launch),.take_q(take_q),.take_uv(take_uv),
                .advance(key_done),.push(slot>=FIRST+1 && slot<=N),
                .rq(rq),.ru(ru),.in_k(relay_k[FIRST-1]),.in_v(relay_v[FIRST-1]),
                .keys(keys),.vals(vals));
            for(j=0;j<DEPTH;j=j+1) begin : tap
                assign relay_k[FIRST+j]=keys[j*16*W+:16*W];
                assign relay_v[FIRST+j]=vals[j*16*W+:16*W];
            end
        end
        for(c=0;c<C;c=c+1) begin : column
            wire active=slot!=c+1;
            wire reverse=slot>=c+2;
            wire first=slot==0 || slot==c+2;
            assign k[c]=reverse ? relay_k[c] : bank_k[slot[1]];
            assign v[c]=reverse ? relay_v[c] : bank_v[slot[1]];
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

// The write pointer marks the oldest resident. Its key and value beats
// are consumed before replacement. All other residents are read in place.
// A one-hot pointer rotates only after completion of the whole token.
module cluster_window #(parameter W=4,D=2,A=$clog2(128/W)) (
    input wire clk,reset,clear,launch,take_q,take_uv,advance,push,
    input wire [A-1:0] rq,ru,
    input wire [16*W-1:0] in_k,in_v,
    output wire [16*W*D-1:0] keys,vals
);
    reg [D-1:0] oldest,resident;
    wire [16*W-1:0] k[0:D-1],v[0:D-1];
    always @(posedge clk) begin
        if(reset || clear) begin oldest<=1; resident<=0; end
        else if(advance && push) begin
            resident<=resident | oldest;
            oldest<=(oldest<<1) | (oldest>>(D-1));
        end
    end
    genvar b,j;
    generate
        for(b=0;b<D;b=b+1) begin : bank
            cached_relay #(.W(W)) storage(
                .clk(clk),.reset(reset),.launch(launch),
                .take_q(take_q),.take_uv(take_uv),
                .source_valid(push && oldest[b]),.sink_valid(resident[b]),
                .rq(rq),.ru(ru),.new_k(in_k),.new_v(in_v),
                .old_k(k[b]),.old_v(v[b]));
        end
        for(j=0;j<D;j=j+1) begin : output_tap
            if(D==1) begin : bypass
                assign keys=k[0];
                assign vals=v[0];
            end else if(D==2) begin : toggle
                assign keys[j*16*W+:16*W]=oldest[j] ? k[1] : k[0];
                assign vals[j*16*W+:16*W]=oldest[j] ? v[1] : v[0];
            end else begin : select
                // Tap j is j+1 entries behind the next write position.
                // All modular arithmetic below is elaboration-time only.
                wire [16*W-1:0] k_or[0:D],v_or[0:D];
                assign k_or[0]=0;
                assign v_or[0]=0;
                for(b=0;b<D;b=b+1) begin : route
                    wire en=oldest[(b+j+1)%D];
                    assign k_or[b+1]=k_or[b] | (k[b] & {16*W{en}});
                    assign v_or[b+1]=v_or[b] | (v[b] & {16*W{en}});
                end
                assign keys[j*16*W+:16*W]=k_or[D];
                assign vals[j*16*W+:16*W]=v_or[D];
            end
        end
    endgenerate
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset && !clear) begin
        if(!oldest || (oldest & (oldest-1))) $fatal(1,"bad cluster rotation");
        if(push && take_q && ^in_k===1'bx) $fatal(1,"undefined cluster injection K");
        if(push && take_uv && ^in_v===1'bx) $fatal(1,"undefined cluster injection V");
    end
`endif
endmodule
