`timescale 1ns/1ps
// Independent KV and Q inputs. A complete token becomes readable on the
// edge after its last write. The controller can wait at slot boundaries.
module cached_cluster_overlap #(parameter W=4,H=1,C=4,N=2*C,F=W,K=2,RELAY_SRAM=1) (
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
    reg [AW:0] fill_addr;
    reg [A-1:0] q_addr,rq,ru;
    reg [4:0] out_word;
    wire [H*C-1:0] can_start,qk,uv,done_pe;
    wire [16*W-1:0] k [0:C-1],v [0:C-1];
    wire [32*H-1:0] maxima [0:C-1],sums [0:C-1];
    wire [128*H-1:0] values [0:C-1];

    assign start_ready=!reset && phase==IDLE && (!start_valid || n_tokens==N);
    assign kv_ready=!reset && phase!=IDLE && fill_addr<N*LINES;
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
    wire [3:0] filled=fill_addr[8:5];
    wire [3:0] need_next=slot<C-1 ? slot+1'b1 : slot-1'b1;
    wire advance=(key_done || phase==WAIT_IO) && io==QUIET &&
                 slot<N+1 && filled>need_next;
    wire last_load=phase==INITIAL_Q && q_write && (&q_addr) && position==C-1;
    wire prime=advance || ((phase==PRIME || last_load) && filled!=0);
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
        if(W!=4 || N!=8 || C!=4 || H!=1 || F!=4 || K!=2 || !RELAY_SRAM) begin : invalid
            unsupported_cluster_overlap_configuration bad();
        end
        for(b=0;b<2;b=b+1) begin : source
            wire prefix=fetch_slot<C && fetch_slot[1]==b;
            wire wave=fetch_slot>=2 && fetch_slot[1]!=b;
            wire needed=prefix || wave;
            wire [SW-1:0] token=prefix ? fetch_slot : injected;
            cluster_overlap_stream stream(
                .clk(clk),.reset(reset),.write(kv_write && fill_token[1]==b),
                .write_token({fill_token[2],fill_token[0]}),.write_addr(fill_addr[4:0]),
                .k_in(k_in),.v_in(v_in),.rq(rq),.ru(ru),
                .prime(prime && needed),.launch(launch && needed),
                .take_q(take_q && needed),.take_uv(take_uv && needed),
                .read_token({token[2],token[0]}),.k(bank_k[b]),.v(bank_v[b]));
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset && needed && (prime || launch || take_q || take_uv)
                                       && token>=filled) $fatal(1,"token read before fill");
`endif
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
            if(kv_write) fill_addr<=fill_addr+1'b1;
            if(take_q) rq<=rq+1'b1;
            if(take_uv) ru<=ru+1'b1;
            case(phase)
                IDLE: if(start_valid && start_ready) begin
                    position<=0; slot<=0; fill_addr<=0; phase<=INITIAL_Q; io<=LOAD;
                end
                PRIME: if(prime) phase<=START_KEY;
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
                            position<=0; phase<=prime ? START_KEY : PRIME; io<=QUIET;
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


// Each token has independent physical 1RW K and V arrays. A write may
// run beside a read on another token, even within the same source group.
module cluster_overlap_stream(
    input wire clk,reset,write,prime,launch,take_q,take_uv,
    input wire [1:0] write_token,read_token,
    input wire [4:0] write_addr,rq,ru,
    input wire [63:0] k_in,v_in,
    output reg [63:0] k,v
);
    wire kr=prime || launch || (take_q && rq<30);
    wire vr=(take_q && (&rq)) || (take_uv && !(&ru));
    wire [4:0] read_addr=prime ? 0 : (launch ? 1 :
                        (vr ? (take_q ? 0 : ru+1'b1) : rq+2));
    wire [63:0] keys[0:3],vals[0:3];
    reg capture_k,capture_v;
    always @(posedge clk) begin
        capture_k<=!reset && kr; capture_v<=!reset && vr;
        if(capture_k) k<=keys[read_token];
        if(capture_v) v<=vals[read_token];
    end
    genvar b;
    generate for(b=0;b<4;b=b+1) begin : tokens
        wire load=write && write_token==b;
        wire read=!reset && read_token==b;
        wire [4:0] addr=load ? write_addr : read_addr;
        fakeram45_32x64 kbank(
            .clk(clk),.ce_in(load || (read && kr)),.we_in(load),
            .addr_in(addr),.wd_in(k_in),.w_mask_in(~64'd0),.rd_out(keys[b]));
        fakeram45_32x64 vbank(
            .clk(clk),.ce_in(load || (read && vr)),.we_in(load),
            .addr_in(addr),.wd_in(v_in),.w_mask_in(~64'd0),.rd_out(vals[b]));
`ifdef SRAM_CHECK
        always @(posedge clk) if(load && read && (kr || vr))
            $fatal(1,"1RW overlap collision");
`endif
    end endgenerate
endmodule
