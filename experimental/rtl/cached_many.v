`timescale 1ns/1ps
// Short initial tile, optional leading singleton, then arbitrary pairs.
// K and V are shared across heads. Both stream requests use the same
// parity-striped single-port cache. See cached_pair.v for cached_relay.
module cached_many #(parameter W=4,H=1,C=4,N=4*C,F=W) (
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
    localparam SW=$clog2(2*N+2), CW=$clog2(C);
    reg [SW-1:0] count,base,size;
    reg paired;
    wire [SW-1:0] high=base+size;
    wire [SW-1:0] stop=paired ? high+C : high;
    wire [SW-1:0] last=paired ? base+stop+1 : high-1;
    wire [SW-1:0] span=paired ? C : size;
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

    assign start_ready=!reset && phase==IDLE && (!start_valid || (n_tokens>0 && n_tokens<=N));
    assign kv_ready=!reset && phase==FILL;
    assign q_ready=!reset && io==LOAD;
    // In a short pair the unused columns preload the lowest rows of
    // the descending query group. They join only on their wave slot.
    assign q_index=phase==INITIAL_Q && position<size ? base+position : stop-1-position;
    assign out_valid=!reset && (io==HEADER || io==EMIT);
    assign out_meta=out_valid && io==HEADER;
    assign out_last=out_valid && io==EMIT && (&out_word);
    assign out_index=phase==FINAL && paired ? stop-1-position : base+position;
    assign out_m=maxima[position];
    assign out_l=sums[position];
    assign out_u=io==EMIT ? values[position] : 0;

    wire kv_write=kv_ready && kv_valid;
    wire q_write=q_ready && q_valid;
    wire launch=phase==START_KEY && (&can_start);
    wire key_done=phase==RUN && (|done_pe);
    wire advance=(key_done || phase==WAIT_IO) && io==QUIET && slot<last;
    wire prime=phase==PRIME || advance;
    wire [SW-1:0] fetch_slot=advance ? slot+1'b1 : slot;
    wire take_q=phase==RUN && (|qk);
    wire take_uv=phase==RUN && (|uv);
    wire extract=out_valid && ((io==HEADER && out_ready) ||
                 (io==EMIT && !(out_last && out_ready)));
    wire [4:0] extract_word=io==HEADER ? 0 : out_word+out_ready;

    // With base even, prefetch the second stream one slot early.
    // With base odd, bypass that stage. The difference of simultaneous
    // source addresses is then odd, irrespective of the first tile size.
    wire staged=paired && !base[0];
    wire [SW-1:0] fill_token=fill_addr/LINES;
    wire [SW-1:0] launch_at=base+2-staged;
    wire [SW-1:0] injected=fetch_slot-launch_at;
    wire prefix_valid=fetch_slot<high;
    wire wave_valid=paired && fetch_slot>=launch_at && fetch_slot+staged<=last;
    wire [16*W-1:0] bank_k[0:1],bank_v[0:1];
    wire [16*W-1:0] relay_k[0:C-1],relay_v[0:C-1];
    wire [16*W-1:0] stage_k,stage_v;
    cached_relay #(.W(W)) prefetch(
        .clk(clk),.reset(reset),.launch(launch),.take_q(take_q),.take_uv(take_uv),
        .source_valid(staged && wave_valid),.sink_valid(staged && slot>=base+2),
        .rq(rq),.ru(ru),.new_k(bank_k[injected[0]]),.new_v(bank_v[injected[0]]),
        .old_k(stage_k),.old_v(stage_v));
    assign relay_k[0]=staged ? stage_k : bank_k[injected[0]];
    assign relay_v[0]=staged ? stage_v : bank_v[injected[0]];
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset && (prime || launch || take_q || take_uv)) begin
        if(prefix_valid && wave_valid && fetch_slot[0]==injected[0])
            $fatal(1,"two reads to one KV bank");
        if((prefix_valid && fetch_slot>=count) || (wave_valid && injected>=count))
            $fatal(1,"unfilled key requested");
    end
`endif
    genvar b,c,h;
    generate
        if((W!=4 && W!=8) || N<2*C || N>65535 || C<2 || H<1 ||
           F<W || F>64 || (128%F)!=0) begin : invalid
            unsupported_many_configuration bad();
        end
        for(b=0;b<2;b=b+1) begin : source
            localparam NT=(N+1-b)/2, BA=$clog2(NT*LINES);
            wire prefix=prefix_valid && fetch_slot[0]==b;
            wire wave=wave_valid && injected[0]==b;
            wire needed=prefix || wave;
            wire [SW-1:0] token=prefix ? fetch_slot : injected;
            wire [15:0] local_key=token/2;
            wire [BA-1:0] local_fill=(fill_token/2)*LINES+fill_addr%LINES;
            cached_broadcast #(.W(W),.N(NT),.F(F)) broadcast(
                .clk(clk),.reset(reset),.kv_write(kv_write && fill_token[0]==b),
                .kv_addr(local_fill),.k_in(k_in),.v_in(v_in),
                .prime(prime && needed),.launch(launch && needed),
                .take_q(take_q && needed),.take_uv(take_uv && needed),
                .key_index(local_key),.k(bank_k[b]),.v(bank_v[b]));
        end
        for(c=0;c<C;c=c+1) begin : column
            wire reverse=paired && slot>=base+c+2;
            wire active=(c<size && slot<=base+c) || reverse;
            // A one-position initial tile has one turnover-only slot.
            // Run one masked arithmetic column as the fixed beat generator.
            wire issue=active || (c==1 && paired && size==1 && slot==base+1);
            wire first=slot==0 || (paired && slot==base+c+2);
            assign k[c]=reverse ? relay_k[c] : bank_k[slot[0]];
            assign v[c]=reverse ? relay_v[c] : bank_v[slot[0]];
            if(c<C-1) begin : synchronous_relay
                cached_relay #(.W(W)) hop(
                    .clk(clk),.reset(reset),.launch(launch),.take_q(take_q),.take_uv(take_uv),
                    .source_valid(reverse),.sink_valid(paired && slot>=base+c+3),.rq(rq),.ru(ru),
                    .new_k(relay_k[c]),.new_v(relay_v[c]),
                    .old_k(relay_k[c+1]),.old_v(relay_v[c+1]));
            end
            for(h=0;h<H;h=h+1) begin : head
                localparam J=c*H+h;
                cached_pe #(.W(W)) pe(
                    .clk(clk),.reset(reset),.q_write(q_write && position==c),
                    .q_addr(q_addr),.q_in(q_in[h*16*W+:16*W]),.launch(launch && issue),
                    .active(active),.first(first),.k(k[c]),.v(v[c]),
                    .extract(extract && position==c),.extract_word(extract_word),
                    .start_ready(can_start[J]),.qk_ready(qk[J]),
                    .uv_ready(uv[J]),.done_valid(done_pe[J]),
                    .m(maxima[c][h*32+:32]),.l(sums[c][h*32+:32]),
                    .u(values[c][h*128+:128]));
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset && phase==RUN) begin
                    if(qk[J] !== (take_q && issue) || uv[J] !== (take_uv && issue) ||
                       done_pe[J] !== (key_done && issue)) $fatal(1,"pair divergence");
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
            paired<=0; count<=0; base<=0; size<=0;
        end else begin
            if(take_q) rq<=rq+1'b1;
            if(take_uv) ru<=ru+1'b1;
            case(phase)
                IDLE: if(start_valid && start_ready) begin
                    position<=0; slot<=0; fill_addr<=0; phase<=FILL;
                    count<=n_tokens; base<=0;
                    size<=(n_tokens-1)%C+1;
                    paired<=(n_tokens-1)%(2*C)>=C;
                end
                FILL: if(kv_write) begin
                    fill_addr<=fill_addr+1'b1;
                    if(fill_addr==count*LINES-1) begin phase<=INITIAL_Q; io<=LOAD; end
                end
                PRIME: phase<=START_KEY;
                START_KEY: if(launch) phase<=RUN;
                RUN,WAIT_IO: begin
                    if(advance) begin
                        slot<=slot+1'b1; phase<=START_KEY;
                        if(paired && slot>=base && slot<high) begin
                            position<=slot-base; io<=HEADER;
                        end
                    end else if(key_done) begin
                        if(slot==last) begin phase<=FINAL; position<=0; io<=HEADER; end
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
                        else if(position+1==span) begin
                            position<=0; phase<=PRIME; io<=QUIET;
                        end else position<=position+1'b1;
                    end
                end
                HEADER: if(out_ready) begin out_word<=0; io<=EMIT; end
                EMIT: if(out_ready) begin
                    out_word<=out_word+1'b1;
                    if(&out_word) begin
                        if(phase!=FINAL) io<=LOAD;
                        else if(position+1==span) begin
                            if(stop==count) begin done<=1; phase<=IDLE; io<=QUIET; end
                            else begin
                                base<=stop; size<=C; paired<=1; position<=0; slot<=0;
                                phase<=INITIAL_Q; io<=LOAD;
                            end
                        end else begin position<=position+1'b1; io<=HEADER; end
                    end
                end
                default: ;
            endcase
        end
    end
endmodule
