`timescale 1ns/1ps
// Continuous causal attention on four full query tiles. One prefix,
// a forward wave, a reverse wave and a final forward wave. The same
// physical 1RW token store serves both directions on each link.
module cached_compact_swap #(parameter W=4,H=1,C=4,N=4*C,F=W) (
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
    localparam LAST=8*C+1, SW=$clog2(LAST+1), CW=$clog2(C),TW=$clog2(N);
    reg [2:0] phase;
    reg [1:0] io;
    reg reloading;
    reg [SW-1:0] slot;
    reg [CW-1:0] position;
    reg [AW:0] fill_addr;
    reg [A-1:0] q_addr,rq,ru;
    reg [4:0] out_word;
    wire [H*C-1:0] can_start,qk,uv,done_pe;
    wire [16*W-1:0] k [0:C-1],v [0:C-1];
    wire [32*H-1:0] maxima [0:C-1],sums [0:C-1];
    wire [128*H-1:0] values [0:C-1];

    wire finish_p=slot<C;
    wire finish_f=slot>=2*C && slot<3*C;
    wire finish_r=slot>=4*C+1 && slot<=5*C;
    wire turnover=finish_p || finish_f || finish_r;
    wire [CW-1:0] target=finish_p ? slot : (finish_f ? 3*C-1-slot : slot-(4*C+1));
    wire [TW-1:0] next_row=finish_p ? 3*C-2-2*target :
                            (finish_f ? C+1+2*target : N-1-target);
    wire [TW-1:0] retiring=finish_p ? target : (finish_f ? 3*C-2-2*target : C+1+2*target);
    reg [TW-1:0] out_tag;
    assign start_ready=!reset && phase==IDLE && (!start_valid || n_tokens==N);
    assign kv_ready=!reset && phase!=IDLE && fill_addr<N*LINES;
    assign q_ready=!reset && (io==LOAD || reloading);
    assign q_index=phase==INITIAL_Q ? position : next_row;
    assign out_valid=!reset && (io==HEADER || io==EMIT);
    assign out_meta=out_valid && io==HEADER;
    assign out_last=out_valid && io==EMIT && (&out_word);
    assign out_index=phase==FINAL ? N-1-position : out_tag;
    assign out_m=maxima[position];
    assign out_l=sums[position];
    assign out_u=io==EMIT ? values[position] : 0;

    wire kv_write=kv_ready && kv_valid;
    wire q_write=q_ready && q_valid;
    wire launch=phase==START_KEY && (&can_start);
    wire key_done=phase==RUN && (|done_pe);
    wire [TW:0] filled=fill_addr[AW:5];
    // Largest source token requested in slot t+1.
    wire [TW-1:0] need_next=slot<C-1 ? slot+1 :
                            slot<3*C-1 ? slot :
                            slot<5*C ? slot-2*C : slot-(4*C+1);
    wire advance=(key_done || phase==WAIT_IO) && io==QUIET &&
                 slot<LAST && filled>need_next && !reloading;
    wire last_load=phase==INITIAL_Q && q_write && (&q_addr) && position==C-1;
    wire prime=advance || ((phase==PRIME || last_load) && filled!=0);
    wire [SW-1:0] fetch_slot=advance ? slot+1'b1 : slot;
    wire take_q=phase==RUN && (|qk);
    wire take_uv=phase==RUN && (|uv);
    // U_MUL cannot fire while extraction is backpressured. QK and the
    // normalization pipeline are independent of the previous numerator.
    wire allow_uv=io==QUIET;
    wire [CW-1:0] q_position=reloading ? target : position;
    wire extract=out_valid && ((io==HEADER && out_ready) ||
                 (io==EMIT && !(out_last && out_ready)));
    wire [4:0] extract_word=io==HEADER ? 0 : out_word+out_ready;

    // F1 and F2 enter at the left end. The other stream supplies
    // broadcast keys first and later enters the array from the right.
    wire f1=fetch_slot>=1 && fetch_slot<3*C;
    wire f2=fetch_slot>=4*C+2;
    wire prefix=fetch_slot<C;
    wire rev=fetch_slot>=2*C+1 && fetch_slot<=5*C;
    wire [TW-1:0] index_a=f2 ? fetch_slot-(4*C+2) : fetch_slot-1;
    wire [TW-1:0] index_b=rev ? fetch_slot-(2*C+1) : fetch_slot;
    wire [63:0] ak,av,bk,bv;
    compact_cache #(.C(C)) cache(
        .clk(clk),.reset(reset),.write(kv_write),.launch(launch),
        .take_q(take_q),.take_uv(take_uv),.prime(prime),
        .write_index(fill_addr[AW-1:5]),.index_a(index_a),.index_b(index_b),
        .valid_a(f1 || f2),.valid_b(prefix || rev),
        .write_addr(fill_addr[4:0]),.rq(rq),.ru(ru),
        .k_in(k_in),.v_in(v_in),.ak(ak),.av(av),.bk(bk),.bv(bv));
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset && (prime || launch || take_q || take_uv)) begin
        if(((f1 || f2) && index_a>=filled) || ((prefix || rev) && index_b>=filled))
            $fatal(1,"incomplete token");
    end
`endif
    wire [63:0] past_k[0:C-2],past_v[0:C-2];
    wire [63:0] from_left_k[0:C-1],from_left_v[0:C-1];
    wire [63:0] from_right_k[0:C-1],from_right_v[0:C-1];
    assign from_left_k[0]=ak;
    assign from_left_v[0]=av;
    assign from_right_k[C-1]=bk;
    assign from_right_v[C-1]=bv;
    // Pair consecutive boundaries. At each slot transition the two
    // roles swap, so the inner column can retain both K and V in place.
    // An unpaired tail uses a regular bidirectional relay.
    wire [C-2:0] left_req,right_req,read_req;
    wire [63:0] physical_k[0:C-2],physical_v[0:C-2];
    genvar b,c,h;
    generate
        if(W!=4 || N!=4*C || N>65535 || C<2 || H<1 || F!=4) begin : invalid
            unsupported_compact_configuration bad();
        end
        for(b=0;b<C-1;b=b+1) begin : link
            // Store only if the receiver needs forwarding in the next
            // slot. A direction switch has a one-slot write gap.
            wire send_right=(slot>=b+1 && slot<3*C-b-2) ||
                            (slot>=4*C+2+b && slot<LAST);
            wire send_left=slot>=3*C-b-1 && slot<4*C+1+b;
            wire read_right=(slot>=b+2 && slot<3*C-b-1) || slot>=4*C+3+b;
            wire read_left=slot>=3*C-b && slot<4*C+2+b;
            wire write=send_right || send_left;
            wire read=read_right || read_left;
            assign left_req[b]=send_left;
            assign right_req[b]=send_right;
            assign read_req[b]=read;
            wire do_write,do_read;
            wire [63:0] wk,wv;
            if((b^1)<C-1) begin : paired
                localparam L=b-(b%2),R=L+1;
                // At even slots physical L *reads* logical L, but if
                // overwritten will serve logical R in the next slot.
                wire reading_left=slot[0]==(b%2);
                assign do_read=reading_left ? read_req[L] : read_req[R];
                assign do_write=reading_left ? left_req[R] : right_req[L];
                assign wk=reading_left ? k[R+1] : k[L];
                assign wv=reading_left ? v[R+1] : v[L];
                assign past_k[b]=slot[0] ? physical_k[b^1] : physical_k[b];
                assign past_v[b]=slot[0] ? physical_v[b^1] : physical_v[b];
`ifdef SRAM_CHECK
                // A suppressed write is legal only on an internal hop
                // consuming the same token from the peer's physical bank.
                always @(posedge clk) if(!reset && launch) begin
                    if(right_req[R] && (!read_req[L] || !link[L].read_right))
                        $fatal(1,"missing rightward retained token");
                    if(left_req[L] && (!read_req[R] || !link[R].read_left))
                        $fatal(1,"missing leftward retained token");
                end
`endif
            end else begin : tail
                assign do_write=write;
                assign do_read=read;
                assign wk=send_left ? k[b+1] : k[b];
                assign wv=send_left ? v[b+1] : v[b];
                assign past_k[b]=physical_k[b];
                assign past_v[b]=physical_v[b];
            end
            cached_relay #(.W(W)) storage(
                .clk(clk),.reset(reset),.launch(launch),.take_q(take_q),.take_uv(take_uv),
                .source_valid(do_write),.sink_valid(do_read),.rq(rq),.ru(ru),
                .new_k(wk),.new_v(wv),.old_k(physical_k[b]),.old_v(physical_v[b]));
            assign from_left_k[b+1]=past_k[b];
            assign from_left_v[b+1]=past_v[b];
            assign from_right_k[b]=past_k[b];
            assign from_right_v[b]=past_v[b];
`ifdef SRAM_CHECK
            reg live,right;
            always @(posedge clk) begin
                if(reset || (start_valid && start_ready)) live<=0;
                else if(key_done) begin live<=write; right<=send_right; end
                if(!reset && launch) begin
                    if(read!==live || (live && right!==read_right))
                        $fatal(1,"unmatched direction or live relay");
                    if((read_left && read_right) || (send_left && send_right))
                        $fatal(1,"direction collision");
                end
            end
`endif
        end
        for(c=0;c<C;c=c+1) begin : column
            wire active=1'b1;
            wire first=slot==0 || slot==1+c || slot==3*C-c || slot==4*C+2+c;
            wire backwards=slot>=3*C-c && slot<4*C+2+c;
            assign k[c]=slot<=c ? bk : backwards ? from_right_k[c] : from_left_k[c];
            assign v[c]=slot<=c ? bv : backwards ? from_right_v[c] : from_left_v[c];
            for(h=0;h<H;h=h+1) begin : head
                localparam J=c*H+h;
                cluster_fused_pe #(.W(W)) pe(
                    .allow_uv(allow_uv),
                    .clk(clk),.reset(reset),.q_write(q_write && q_position==c),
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
                    if(q_write && (take_q || !turnover))
                        $fatal(1,"bad query reload window");
                    if(extract && position==c && (!first || take_uv))
                        $fatal(1,"unsafe state extraction");
                end
`endif
            end
        end
    endgenerate
    always @(posedge clk) begin
        done<=0;
        if(reset) begin
            phase<=IDLE; io<=QUIET; reloading<=0; out_tag<=0; slot<=0; fill_addr<=0; position<=0;
            q_addr<=0; out_word<=0; rq<=0; ru<=0;
        end else begin
            if(kv_write) fill_addr<=fill_addr+1'b1;
            if(take_q) rq<=rq+1'b1;
            if(take_uv) ru<=ru+1'b1;
            if(take_q && (&rq) && turnover) reloading<=1;
            if(reloading && q_write) begin
                q_addr<=q_addr+1'b1;
                if(&q_addr) reloading<=0;
            end
            case(phase)
                IDLE: if(start_valid && start_ready) begin
                    position<=0; slot<=0; fill_addr<=0; phase<=INITIAL_Q; io<=LOAD;
                end
                PRIME: if(prime) phase<=START_KEY;
                START_KEY: if(launch) phase<=RUN;
                RUN,WAIT_IO: begin
                    if(advance) begin
                        slot<=slot+1'b1; phase<=START_KEY;
                        if(turnover) begin position<=target; out_tag<=retiring; io<=HEADER; end
                    end else if(key_done) begin
                        if(slot==LAST) begin phase<=FINAL; position<=0; io<=HEADER; end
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
                        if(phase!=FINAL) io<=QUIET;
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
