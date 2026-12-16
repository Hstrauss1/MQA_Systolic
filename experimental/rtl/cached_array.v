`timescale 1ns/1ps
// C causal query positions, H heads per position, W lanes per PE. Fill all
// K and V once, then alternate loading a tile, scanning its prefix and
// draining complete binary32 state. All streams are token-major, LSB first.
module cached_array #(parameter W=4,H=2,C=3,N=16,F=64) (
    input wire clk,reset,start_valid,
    output wire start_ready,
    input wire [15:0] n_tokens,
    input wire kv_valid,
    output wire kv_ready,
    input wire [16*F-1:0] k_in,v_in,
    input wire q_valid,
    output wire q_ready,
    input wire [16*W*H-1:0] q_in,
    output wire out_valid,
    input wire out_ready,
    output wire out_meta,out_last,
    output wire [15:0] out_index,
    output wire [32*H-1:0] out_m,out_l,
    output wire [128*H-1:0] out_u,
    output reg done
);
    localparam IDLE=0,FILL=1,LOAD_Q=2,PRIME=3,START_KEY=4,RUN=5,HEADER=6,EMIT=7;
    localparam LINES=128/F, AW=$clog2(N*LINES), A=$clog2(128/W);
    localparam TW=$clog2(N+1), SW=$clog2(C+1);
    reg [2:0] phase;
    reg [TW-1:0] count,base,key;
    reg [SW-1:0] size,position;
    reg [AW-1:0] fill_addr;
    reg [A-1:0] q_addr;
    reg [4:0] out_word;
    wire [TW-1:0] hi=base+size;
    wire [SW-1:0] tail=n_tokens[TW-1:0]%C;
    wire [3:0] flags [0:H*C-1];
    wire [16*W-1:0] k,v;
    wire [32*H-1:0] maxima [0:C-1],sums [0:C-1];
    wire [128*H-1:0] values [0:C-1];

    assign start_ready=!reset && phase==IDLE && (!start_valid || (n_tokens>0 && n_tokens<=N));
    assign kv_ready=!reset && phase==FILL;
    assign q_ready=!reset && phase==LOAD_Q;
    assign out_valid=!reset && (phase==HEADER || phase==EMIT);
    assign out_meta=out_valid && phase==HEADER;
    assign out_last=out_valid && phase==EMIT && (&out_word);
    assign out_index=base+position;
    assign out_m=maxima[position];
    assign out_l=sums[position];
    assign out_u=phase==EMIT ? values[position] : 0;

    wire kv_write=kv_ready && kv_valid;
    wire q_write=q_ready && q_valid;
    wire launch=phase==START_KEY && flags[0][3];
    wire key_done=phase==RUN && flags[0][0];
    wire more=key+1<hi;
    wire advance=key_done && more;
    wire prime=phase==PRIME || advance;
    wire [15:0] fetch_key=advance ? key+1'b1 : key;
    wire take_q=phase==RUN && flags[0][2];
    wire take_uv=phase==RUN && flags[0][1];
    // A stalled consumer repeats the current address. Each accepted header
    // prefetches the first output word for the next clock.
    wire extract=out_valid && ((phase==HEADER && out_ready) ||
                  (phase==EMIT && !(out_last && out_ready)));
    wire [4:0] extract_word=phase==HEADER ? 0 : out_word+out_ready;

    cached_broadcast #(.W(W),.N(N),.F(F)) broadcast(
        .clk(clk),.reset(reset),.kv_write(kv_write),.kv_addr(fill_addr),
        .k_in(k_in),.v_in(v_in),.prime(prime),.launch(launch),
        .take_q(take_q),.take_uv(take_uv),.key_index(fetch_key),.k(k),.v(v));

    genvar c,h;
    generate
        if((W!=4 && W!=8) || N<1 || N>65535 || C<1 || H<1 ||
           F<W || F>64 || (128%F)!=0) begin : invalid
            unsupported_cached_configuration bad();
        end
        for(c=0;c<C;c=c+1) begin : column
            wire active=c<size && key<=base+c;
            for(h=0;h<H;h=h+1) begin : head
                localparam J=c*H+h;
                cached_pe #(.W(W)) pe(
                    .clk(clk),.reset(reset),.q_write(q_write && position==c),
                    .q_addr(q_addr),.q_in(q_in[h*16*W+:16*W]),.launch(launch),
                    .active(active),.first(key==0),.k(k),.v(v),
                    .extract(extract && position==c),.extract_word(extract_word),
                    .start_ready(flags[J][3]),.qk_ready(flags[J][2]),
                    .uv_ready(flags[J][1]),.done_valid(flags[J][0]),
                    .m(maxima[c][h*32+:32]),.l(sums[c][h*32+:32]),
                    .u(values[c][h*128+:128]));
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset && flags[J]!==flags[0])
                    $fatal(1,"divergent cached PE control");
`endif
            end
        end
    endgenerate
    always @(posedge clk) begin
        done<=0;
        if(reset) begin
            phase<=IDLE; fill_addr<=0; position<=0; q_addr<=0; out_word<=0;
            count<=0; base<=0; key<=0; size<=0;
        end else case(phase)
            IDLE: if(start_valid && start_ready) begin
                count<=n_tokens; base<=0; key<=0; position<=0;
                size<=tail==0 ? C : tail;
                fill_addr<=0; q_addr<=0; phase<=FILL;
            end
            FILL: if(kv_write) begin
                fill_addr<=fill_addr+1'b1;
                if(fill_addr/LINES+1==count && fill_addr%LINES==LINES-1) phase<=LOAD_Q;
            end
            LOAD_Q: if(q_write) begin
                q_addr<=q_addr+1'b1;
                if(&q_addr) begin
                    if(position+1==size) begin position<=0; key<=0; phase<=PRIME; end
                    else position<=position+1'b1;
                end
            end
            PRIME: phase<=START_KEY;
            START_KEY: if(launch) phase<=RUN;
            RUN: if(key_done) begin
                if(more) begin key<=key+1'b1; phase<=START_KEY; end
                else begin position<=0; phase<=HEADER; end
            end
            HEADER: if(out_ready) begin out_word<=0; phase<=EMIT; end
            EMIT: if(out_ready) begin
                out_word<=out_word+1'b1;
                if(&out_word) begin
                    if(position+1<size) begin position<=position+1'b1; phase<=HEADER; end
                    else if(hi<count) begin
                        base<=hi; size<=C; position<=0; phase<=LOAD_Q;
                    end else begin done<=1; phase<=IDLE; end
                end
            end
            default: phase<=IDLE;
        endcase
    end
endmodule
