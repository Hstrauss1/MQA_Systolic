`timescale 1ns/1ps
// One d=128 head. Supply one start per key, last marks the end of the row.
// LANES is a power-of-two divisor of 128 (tested at 4 and 8), BLOCK >= 1.
// Each key consumes 128/LANES QK beats then as many V beats.
// After last, emit 128 scalar FP32 numerators with constant max and sum.
module block_sram_pe #(parameter LANES=4, BLOCK=32) (
    input wire clk, reset,
    input wire start_valid, output wire start_ready, input wire last,
    input wire qk_valid, output wire qk_ready,
    input wire [16*LANES-1:0] q, k,
    input wire v_valid, output wire v_ready,
    input wire [16*LANES-1:0] v,
    output wire out_valid, input wire out_ready, output wire out_last,
    output wire [31:0] out_m, out_l, out_u
);
    localparam BEATS=128/LANES, ADDR=(BEATS>1 ? $clog2(BEATS) : 1);
    localparam COUNT=(BLOCK>1 ? $clog2(BLOCK) : 1);
    localparam KEY=0, RUN=1, COMPARE=2, DIFF=3, WAIT_EXP=4, MERGE=5, EMIT=6;
    reg [2:0] phase;
    reg [COUNT-1:0] position;
    reg [ADDR-1:0] read_beat, write_beat;
    reg [31:0] local_m, local_l, total_m, total_l;
    reg ending, have_total, larger_local;
    reg [7:0] index;
    reg [2:0] delay_count;
    wire pe_ready, pe_done, write_valid;
    wire [31:0] pe_m, pe_l;
    wire [32*LANES-1:0] pe_u;
    // The current block has LANES/2 one-port 64-bit banks. Prefetch the next
    // input beat on acceptance. A result can write over the prefetch port
    // for one cycle, so hold its previous output across that cycle.
    wire [32*LANES-1:0] ram_out;
    reg [32*LANES-1:0] hold;
    reg was_write;
    wire [32*LANES-1:0] read_word = was_write ? hold : ram_out;
    wire [6:0] ahead = index[6:0]+7'd1;
    wire [ADDR-1:0] next_local = phase==MERGE ? ahead/LANES :
                      phase==RUN && !pe_done ? read_beat+(v_ready && v_valid) : 0;
    wire [4:0] loc_addr = write_valid ? write_beat : next_local;
    genvar bank;
    generate for(bank=0;bank<LANES/2;bank=bank+1) begin: local_bank
        fakeram45_32x64 ram(.clk(clk),.ce_in(!reset && (phase==RUN || phase==MERGE ||
                        phase==WAIT_EXP)),.we_in(write_valid),.addr_in(loc_addr),
                        .wd_in(pe_u[64*bank+:64]),.w_mask_in(~64'd0),
                        .rd_out(ram_out[64*bank+:64]));
    end endgenerate
    always @(posedge clk) begin
        was_write<=write_valid && !reset;
        if(write_valid) hold<=ram_out;
    end
    assign start_ready = phase==KEY && pe_ready;
    attention_pe #(.PIPE_EXP(1),.LANES(LANES),.DOT_LANES(LANES),.OVERLAP(1)) pe(
        .clk(clk),.reset(reset),.start_valid(phase==KEY && start_valid),
        .start_ready(pe_ready),.first(position==0),.m_in(local_m),.l_in(local_l),
        .qk_valid(qk_valid),.qk_ready(qk_ready),.q(q),.k(k),
        .uv_valid(v_valid),.uv_ready(v_ready),.u_in(read_word),.v(v),
        .u_valid(write_valid),.u_ready(1'b1),.u_out(pe_u),
        .done_valid(pe_done),.done_ready(1'b1),.m_out(pe_m),.l_out(pe_l),.score()
    );

    // Merge one denominator and 128 numerator words through the same
    // three stages. The state with larger maximum has unit scale.
    wire [31:0] local_key = local_m[31] ? ~local_m : (local_m ^ 32'h80000000);
    wire [31:0] total_key = total_m[31] ? ~total_m : (total_m ^ 32'h80000000);
    wire [31:0] low_m = larger_local ? total_m : local_m;
    wire [31:0] high_m = larger_local ? local_m : total_m;
    reg [31:0] delta, scale, low, high, product, bypass;
    wire [31:0] factor, sum, scaled;
    fp32_add plus(phase==DIFF ? low_m : product,
                  phase==DIFF ? high_m ^ 32'h80000000 : bypass, sum);
    fp32_exp_pipe exponential(clk,delta,factor);
    fp32_mul times_scale(low,scale,scaled);
    wire [31:0] local_word = index==128 ? local_l :
                          read_word[(index[6:0]%LANES)*32+:32];
    wire [31:0] merged_word = have_total ? sum : bypass;
    // Pack two FP32 numerators per word. Read before an even scalar,
    // hold the high half for the odd scalar, and write the previous pair
    // on the free even cycle. The last write (bank 1) can coincide with
    // prefetch of word 0 (bank 0) for EMIT.
    wire [63:0] total_out [0:1];
    reg [31:0] odd, low_half;
    reg [63:0] pair;
    wire [63:0] packed_word = total_out[index[6]];
    wire [31:0] total_word = index==128 ? total_l :
                                  index[0] ? odd : packed_word[31:0];
    wire [6:0] dst = index[6:0]-7'd4;
    wire write_pair = phase==MERGE && !index[0] && index>=4 && index<=130;
    wire [6:0] next_total = phase==EMIT ? (out_ready ? ahead : index[6:0]) :
                         phase==MERGE && index<127 ? ahead : 0;
    wire read_pair = phase==EMIT || (phase==WAIT_EXP && delay_count==0) ||
                     (phase==MERGE && index[0] && index<127 && have_total) ||
                     (phase==MERGE && index==130 && ending);
    generate for(bank=0;bank<2;bank=bank+1) begin: total_bank
        wire wr = write_pair && dst[6]==bank;
        wire rd = read_pair && next_total[6]==bank;
        fakeram45_32x64 ram(.clk(clk),.ce_in(!reset && (wr || rd)),.we_in(wr),
                       .addr_in(wr ? dst[5:1] : next_total[5:1]),.wd_in(pair),
                       .w_mask_in(~64'd0),.rd_out(total_out[bank]));
`ifdef SRAM_CHECK
        always @(posedge clk) if (!reset && wr && rd) $fatal(1,"RAM port collision");
`endif
    end endgenerate
    always @(posedge clk) if(phase==MERGE) begin
        if(!index[0]) begin
            odd<=packed_word[63:32];
            low_half<=merged_word;
        end else pair<={merged_word,low_half};
    end
    assign out_valid = !reset && phase==EMIT;
    assign out_last = out_valid && index==127;
    assign out_m = total_m;
    assign out_l = total_l;
    assign out_u = index[0] ? packed_word[63:32] : packed_word[31:0];

    // No clearing RAM on reset. First-key and first-block bypasses
    // guarantee no stale state can affect output after reset or a new row.
    always @(posedge clk) begin
        if (reset) begin
            phase<=KEY; position<=0; have_total<=0;
        end else case (phase)
            KEY: if (start_valid && pe_ready) begin
                phase<=RUN; ending<=last; read_beat<=0; write_beat<=0;
            end
            RUN: begin
                if (v_valid && v_ready) read_beat<=read_beat+1'b1;
                if (write_valid) begin
                    write_beat<=write_beat+1'b1;
                end
                if (pe_done) begin
                    local_m<=pe_m; local_l<=pe_l;
                    if (ending || position==BLOCK-1) begin
                        position<=0; index<=0;
                        if (have_total) phase<=COMPARE;
                        else begin larger_local<=1; phase<=MERGE; end
                    end else begin position<=position+1'b1; phase<=KEY; end
                end
            end
            COMPARE: begin
                larger_local<=local_key>total_key;
                phase<=DIFF;
            end
            DIFF: begin
                delta<=sum; delay_count<=5; phase<=WAIT_EXP;
            end
            WAIT_EXP: if (delay_count!=0) delay_count<=delay_count-1'b1;
                      else begin scale<=factor; phase<=MERGE; end
            MERGE: begin
                if (index<=128) begin
                    low<=larger_local ? total_word : local_word;
                    high<=larger_local ? local_word : total_word;
                end
                product<=scaled;
                bypass<=high;
                if (index==130) begin
                    total_l<=merged_word; total_m<=high_m; have_total<=1;
                    index<=0; phase<=ending ? EMIT : KEY;
                end else index<=index+1'b1;
            end
            EMIT: if (out_ready) begin
                if (index==127) begin have_total<=0; phase<=KEY; end
                else index<=index+1'b1;
            end
            default: phase<=KEY;
        endcase
    end
endmodule
