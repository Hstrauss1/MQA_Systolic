`timescale 1ns/1ps
// Matched serial baseline for block_sram_pe. Same local SRAM and arithmetic,
// no rolling total or block merge. First key suppresses stale vector state.
module block_sram_serial #(parameter LANES=4) (
    input wire clk, reset,
    input wire start_valid, output wire start_ready, input wire last,
    input wire qk_valid, output wire qk_ready,
    input wire [16*LANES-1:0] q, k,
    input wire v_valid, output wire v_ready,
    input wire [16*LANES-1:0] v,
    output wire out_valid, input wire out_ready, output wire out_last,
    output wire [31:0] out_m, out_l, out_u
);
    localparam BEATS=128/LANES, ADDR=$clog2(BEATS);
    localparam KEY=0, RUN=1, EMIT=2;
    reg [1:0] phase;
    reg first,ending;
    reg [6:0] index;
    reg [ADDR-1:0] read_beat,write_beat;
    reg [31:0] local_m,local_l;
    wire pe_ready,pe_done,write_valid;
    wire [31:0] pe_m,pe_l;
    wire [32*LANES-1:0] pe_u,ram_out;
    reg [32*LANES-1:0] hold;
    reg was_write;
    wire [32*LANES-1:0] read_word=was_write ? hold : ram_out;
    // The done edge prefetches address zero. During EMIT the macro itself
    // registers the next address on acceptance and repeats it on stalls.
    wire [6:0] ahead=index+7'd1;
    wire [ADDR-1:0] next_local=phase==EMIT ? (out_ready ? ahead : index)/LANES :
                       phase==RUN && !pe_done ? read_beat+(v_ready && v_valid) : 0;
    wire [4:0] loc_addr=write_valid ? write_beat : next_local;
    genvar bank;
    generate for(bank=0;bank<LANES/2;bank=bank+1) begin : local_bank
        fakeram45_32x64 ram(.clk(clk),.ce_in(!reset && (phase==RUN || phase==EMIT)),
                         .we_in(write_valid),.addr_in(loc_addr),
                         .wd_in(pe_u[64*bank+:64]),.w_mask_in(~64'd0),
                         .rd_out(ram_out[64*bank+:64]));
    end endgenerate
    always @(posedge clk) begin
        was_write<=write_valid && !reset;
        if(write_valid) hold<=ram_out;
    end
    assign start_ready=phase==KEY && pe_ready;
    attention_pe #(.PIPE_EXP(1),.LANES(LANES),.DOT_LANES(LANES),.OVERLAP(1)) pe(
        .clk(clk),.reset(reset),.start_valid(phase==KEY && start_valid),
        .start_ready(pe_ready),.first(first),.m_in(local_m),.l_in(local_l),
        .qk_valid(qk_valid),.qk_ready(qk_ready),.q(q),.k(k),
        .uv_valid(v_valid),.uv_ready(v_ready),.u_in(read_word),.v(v),
        .u_valid(write_valid),.u_ready(1'b1),.u_out(pe_u),
        .done_valid(pe_done),.done_ready(1'b1),.m_out(pe_m),.l_out(pe_l),.score()
    );
    assign out_valid=!reset && phase==EMIT;
    assign out_last=out_valid && index==127;
    assign out_m=local_m;
    assign out_l=local_l;
    assign out_u=read_word[(index%LANES)*32+:32];
    always @(posedge clk) begin
        if(reset) begin
            phase<=KEY; first<=1;
        end else case(phase)
            KEY: if(start_valid && pe_ready) begin
                phase<=RUN; ending<=last; read_beat<=0; write_beat<=0;
            end
            RUN: begin
                if(v_valid && v_ready) read_beat<=read_beat+1'b1;
                if(write_valid) write_beat<=write_beat+1'b1;
                if(pe_done) begin
                    local_m<=pe_m; local_l<=pe_l; first<=ending;
                    index<=0; phase<=ending ? EMIT : KEY;
                end
            end
            EMIT: if(out_ready) begin
                if(index==127) phase<=KEY;
                else index<=index+1'b1;
            end
            default: phase<=KEY;
        endcase
    end
endmodule
