`timescale 1ns/1ps
// One W8 head. Input Q blocks have 16 beats. The last key in each row
// opens a new Q installation window. Drive k and v when the PE asks.
// Output is a header followed by 32 labeled 128-bit U beats.
module wide_turnover(
    input wire clk,reset,
    input wire key_valid,key_last,
    output wire key_ready,
    input wire q_valid,
    output wire q_ready,
    input wire [127:0] q,k,v,
    output wire take_k,take_v,
    input wire out_ready,
    output wire out_valid,out_meta,out_last,
    output wire [4:0] out_word,
    output wire [31:0] out_m,out_l,
    output wire [127:0] out_u
);
    reg running,next_first,first_hold,last_hold,priming,started_v;
    reg [4:0] loaded,dots;
    reg [2:0] value_pipe;
    reg sending;
    reg [5:0] beat;
    wire can_start,done;
    wire [127:0] u;
    // A late key command must not begin Q reads halfway through a drain.
    assign key_ready=!reset && !running && can_start && loaded==16 && (!sending || beat==0);
    wire launch=key_valid && key_ready;
    wire first=launch ? next_first : first_hold;

    // While banks 0/1 supply Q, drain the high half from banks 2/3.
    // The first low-half access is no earlier than clock 16. The SRAM
    // contract invalidates idle reads, so repeat a held U access.
    function [4:0] permute;
        input [4:0] n;
        begin permute={n[3:0],~n[4]}; end
    endfunction
    assign out_valid=sending && !reset;
    assign out_meta=out_valid && beat==0;
    assign out_last=out_valid && beat==32;
    assign out_word=beat==0 ? 0 : permute(beat[4:0]-5'd1);
    assign out_u=out_valid && !out_meta ? u : 128'd0;
    wire retire=out_last && out_ready;
    wire extract=out_valid && (out_ready || !out_meta) && !retire;
    wire [4:0] index=permute(beat[4:0]-5'd1+out_ready);
    wire allow_uv=!sending || retire;

    // Normal turnover slots 18..33 follow the prior-U prefetch at 17.
    // A one-key middle row must wait for the old drain instead. It has
    // no prior-U reads, so fill unused slots between U writes. With
    // OVERLAP=1 and u_ready tied high, a V beat writes U three ticks later.
    // Any incomplete installation may resume in idle after extraction.
    wire refill=last_hold && dots==16 && !priming &&
                (first_hold ? !value_pipe[2] : (!started_v && !take_v));
    assign q_ready=!reset && !sending && loaded<16 && (!running || refill);
    wire load_q=q_ready && q_valid;

    cluster_fused_pe #(.W(8)) pe(
        .clk(clk),.reset(reset),.q_write(load_q),.q_addr(loaded[3:0]),.q_in(q),
        .launch(launch),.active(running || launch),.first(first),
        .k(k),.v(v),.extract(extract),.extract_word(index),.allow_uv(allow_uv),
        .start_ready(can_start),.qk_ready(take_k),.uv_ready(take_v),
        .done_valid(done),.m(out_m),.l(out_l),.u(u));

    always @(posedge clk) begin
        if(reset) begin
            running<=0; next_first<=1; first_hold<=0; last_hold<=0;
            loaded<=0; dots<=0; priming<=0; started_v<=0; value_pipe<=0;
            sending<=0; beat<=0;
        end else begin
            priming<=take_k && dots==15;
            value_pipe<={value_pipe[1:0],take_v};
            if(launch) begin
                running<=1; first_hold<=next_first; next_first<=key_last;
                last_hold<=key_last; dots<=0; started_v<=0;
                if(key_last) loaded<=0;
            end
            if(load_q) loaded<=loaded+1'b1;
            if(take_k) dots<=dots+1'b1;
            if(take_v) started_v<=1;
            if(out_valid && out_ready) begin
                if(out_last) begin sending<=0; beat<=0; end
                else beat<=beat+1'b1;
            end
            if(done) begin
                running<=0;
                if(last_hold) begin sending<=1; beat<=0; end
            end
        end
    end
endmodule
