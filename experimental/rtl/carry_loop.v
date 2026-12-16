`timescale 1ns/1ps
// Fixed physical design W4/H1/C2, 1..8 causal rows. Every Q enters only
// once. Every subsequent appearance at PE0 reads the local feedback store.
// KV is ordered by token, one complete pair of resident rows per pass.
// REFILL 0 serializes loads. 1 overwrites consumed words in their own single-
// port banks. 2 also starts PE0's next pass while PE1 finishes the old one.
module carry_loop #(parameter REFILL=0) (
    input wire clk,reset,start_valid,
    output wire start_ready,
    input wire [15:0] n_tokens,
    input wire kv_valid,
    output wire kv_ready,
    input wire [63:0] k_in,v_in,
    input wire q_valid,
    output wire q_ready,
    input wire [63:0] q_in,
    output wire out_valid,
    input wire out_ready,
    output wire [15:0] out_index,
    output wire out_last,
    output wire [127:0] out_data,
    output reg done
);
    localparam IDLE=0, LOAD=1, START=2, RUN=3, PREFETCH=4;
    reg [2:0] phase;
    reg [3:0] n,base,slot;
    reg col;
    reg [4:0] addr,rq,ru,wu;
    assign start_ready=!reset && phase==IDLE && (!start_valid || (n_tokens!=0 && n_tokens<=8));
    wire refill_ready;
    assign kv_ready=!reset && (phase==LOAD || refill_ready);
    wire load=kv_ready && kv_valid && phase==LOAD;
    wire end_load=load && (&addr) && (col || base+1>=n);
    wire [1:0] load_mask=col ? {load,1'b0} : {1'b0,load};

    wire core_ready,qk_ready,uv_ready,u_valid,done_valid,live,mismatch;
    wire [15:0] left;
    wire [127:0] u_out;
    wire [31:0] m_out,l_out;
    wire inject=slot<n;
    wire first=base==0;
    wire replay=!first && inject;
    // The last PE can be a pass behind PE0. Carry its exact tag forward.
    reg [3:0] retired,retire_base;
    reg occupied;
    wire last_in=inject && slot+1==n;
    wire [1:0] replace;
    assign replace[0]=last_in && base+2<n;
    assign replace[1]=occupied && retired+1==n && retire_base+3<n;
    wire advance_early=REFILL==2 && last_in && base+3<n;
    wire [15:0] remaining=!inject ? 0 : slot==base ? 1 : 2;
    wire launching=!reset && phase==START;
    wire launch=launching && core_ready;
    assign q_ready=!reset && qk_ready && first && inject;
    wire qk_valid=!first || !inject || q_valid;
    wire take_q=qk_ready && qk_valid;
    wire take_uv=uv_ready;
    wire final_row=live && retired<retire_base+2;
    wire feedback=live && !final_row;
    wire sink_ready=!final_row || out_ready;
    wire send_u=u_valid && sink_ready;
    wire commit=done_valid && sink_ready;
    // A completed row streams its numerator, then its M,L trailer.
    // Unfinished rows never use this interface.
    assign out_index={12'd0,retired};
    assign out_valid=!reset && final_row && (u_valid || done_valid);
    assign out_last=out_valid && done_valid;
    assign out_data=done_valid ? {64'd0,m_out,l_out} : u_out;

    // Read the first row's metadata during the last KV write, then
    // prefetch the next row while this one launches. A commit is later
    // than launch, so a single 1RW macro suffices.
    wire init_meta=end_load || phase==PREFETCH;
    wire mr=!first && (init_meta || (launch && slot+1<n));
    wire mw=feedback && commit;
    wire [4:0] maddr=mw ? retired : init_meta ? base : slot+1'b1;
    wire [63:0] mrd;
    reg [63:0] mhold;
    reg mfresh;
    wire [63:0] pair=replay ? (mfresh ? mrd : mhold) : 0;
    fakeram45_32x64 meta(.clk(clk),.ce_in(!reset && (mr || mw)),.we_in(mw),
        .addr_in(maddr),.wd_in({m_out,l_out}),.w_mask_in(~64'd0),.rd_out(mrd));

    // Slots inject in ascending order. The row read by PE0 is i and the
    // simultaneous return belongs to i-1. Only rows 2..7 can be unfinished.
    wire qr=replay && (launch || (take_q && !(&rq)));
    wire qw=first && inject && slot>=2 && take_q;
    wire ur=replay && ((take_q && (&rq)) || (take_uv && !(&ru)));
    wire uw=feedback && send_u;
    wire [4:0] qaddr=qw ? rq : launch ? 0 : rq+1'b1;
    wire [4:0] unext=take_q ? 0 : ru+1'b1;
    wire [63:0] qrd[2:7];
    wire [127:0] urd[2:7];
    reg [127:0] uhold;
    reg ufresh;
    // Q is consumed every cycle after launch on a replay. There is no
    // external Q dependency until the next command. U has a capture
    // cycle between beats, even when the final output is backpressured.
    wire [63:0] query=!inject ? 0 : first ? q_in : qrd[slot];
    wire [127:0] prior=replay ? uhold : 0;
    genvar j,lane;
    generate for(j=2;j<8;j=j+1) begin : row
        wire rd=ur && slot==j;
        wire wr=uw && retired==j;
        fakeram45_32x64 qs(.clk(clk),.ce_in(!reset && (qr || qw) && slot==j),.we_in(qw),
            .addr_in(qaddr),.wd_in(q_in),.w_mask_in(~64'd0),.rd_out(qrd[j]));
        for(lane=0;lane<2;lane=lane+1) begin : half
            fakeram45_32x64 us(.clk(clk),.ce_in(!reset && (rd || wr)),.we_in(wr),
                .addr_in(wr ? wu : unext),.wd_in(u_out[64*lane+:64]),
                .w_mask_in(~64'd0),.rd_out(urd[j][64*lane+:64]));
        end
`ifdef SRAM_CHECK
        always @(posedge clk) if(!reset && rd && wr) $fatal(1,"U row collision");
`endif
    end endgenerate

    generate if(REFILL==0) begin : serial
    assign refill_ready=0;
    banked_array #(.W(4),.H(1),.C(2),.ISOLATE(1),.SRAM(1)) core(
        .clk(clk),.reset(reset),.load(load_mask),.load_addr(addr),.k_in(k_in),.v_in(v_in),
        .start_valid(launching),.start_ready(core_ready),.inject(inject),.first(first),
        .remaining(remaining),.qk_valid(qk_valid),.qk_ready(qk_ready),.q_in(query),
        .uv_valid(1'b1),.uv_ready(uv_ready),.u_in(prior),.m_in(pair[63:32]),.l_in(pair[31:0]),
        .u_ready(sink_ready),.u_valid(u_valid),.u_out(u_out),.done_ready(sink_ready),
        .done_valid(done_valid),.live(live),.left(left),.m_out(m_out),.l_out(l_out),.mismatch(mismatch));
    end else begin : overlapped
    stationary_refill #(.C(2),.H(1),.W(4)) core(
        .clk(clk),.reset(reset),.load(load_mask),.load_addr(addr),.k_in(k_in),.v_in(v_in),
        .replace(replace),.refill_valid(kv_valid),.refill_ready(refill_ready),
        .start_valid(launching),.start_ready(core_ready),.inject(inject),.first(first),
        .remaining(remaining),.qk_valid(qk_valid),.qk_ready(qk_ready),.q_in(query),
        .uv_valid(1'b1),.uv_ready(uv_ready),.u_in(prior),.m_in(pair[63:32]),.l_in(pair[31:0]),
        .u_ready(sink_ready),.u_valid(u_valid),.u_out(u_out),.done_ready(sink_ready),
        .done_valid(done_valid),.live(live),.left(left),.m_out(m_out),.l_out(l_out),.mismatch(mismatch));
    end endgenerate

    always @(posedge clk) begin
        done<=0;
        if(reset) begin
            phase<=IDLE; n<=0; base<=0; slot<=0; col<=0; addr<=0;
            occupied<=0; retired<=0; retire_base<=0;
            rq<=0; ru<=0; wu<=0; mfresh<=0; ufresh<=0;
        end else begin
            mfresh<=mr;
            if(mfresh) mhold<=mrd;
            // When just two queries remain, the old pass returns its last
            // row after the new pass has already prefetched that row's M,L.
            // Forward the just-committed metadata across this RAW hazard.
            if(REFILL==2 && mw && inject && retired==slot+1)
                mhold<={m_out,l_out};
            ufresh<=ur;
            if(ufresh) uhold<=urd[slot];
            if(take_q) rq<=rq+1'b1;
            if(take_uv) ru<=ru+1'b1;
            if(send_u) wu<=wu+1'b1;
            case(phase)
                IDLE: if(start_valid && start_ready) begin
                    n<=n_tokens[3:0]; base<=0; slot<=0; phase<=LOAD; col<=0; addr<=0;
                end
                LOAD: if(load) begin
                    addr<=addr+1'b1;
                    if(&addr) col<=!end_load;
                    if(end_load) begin phase<=START; slot<=base; end
                end
                PREFETCH: phase<=START;
                START: if(launch) phase<=RUN;
                RUN: if(commit) begin
                    occupied<=inject; retired<=slot; retire_base<=base;
                    if(advance_early) begin
                        // Next pass has at least two queries. The first
                        // one's result is in SRAM by this commit. A single
                        // remaining query must instead wait for the drain.
                        base<=base+2; slot<=base+2; phase<=PREFETCH;
                    end else if(slot==n) begin
                        if(base+2>=n) begin phase<=IDLE; done<=1; end
                        else begin
                            base<=base+2; slot<=base+2;
                            phase<=REFILL==0 ? LOAD : PREFETCH;
                        end
                    end else begin slot<=slot+1'b1; phase<=START; end
                end
            endcase
        end
    end
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset) begin
        if(mismatch!==0 || (mr && mw) || (qr && qw)) $fatal(1,"port or phase mismatch");
        if(launch && (rq!=0 || ru!=0 || wu!=0)) $fatal(1,"misaligned beat counters");
        if(launch && replay && ^pair===1'bx) $fatal(1,"invalid metadata");
        if(take_q && inject && ^query===1'bx) $fatal(1,"invalid query");
        if(take_uv && replay && (ufresh || ^prior===1'bx)) $fatal(1,"invalid U");
        if(commit && (live!==occupied || (live && left!==0))) $fatal(1,"lost output");
    end
`endif
endmodule
