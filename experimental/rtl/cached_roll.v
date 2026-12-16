`timescale 1ns/1ps
// Two full ascending tiles, rolling output and query turnover but no relay.
// Retire each diagonal one slot after it completes, so the boundary
// only stalls for the last column. Its final Q beat primes K0.
module cached_roll #(parameter W=4,H=1,C=4,N=2*C,F=W) (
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
    localparam SW=$clog2(3*C), CW=$clog2(C);
    reg [2:0] phase;
    reg [1:0] io;
    reg [SW-1:0] slot;
    reg [CW-1:0] position;
    reg [AW-1:0] fill_addr;
    reg [A-1:0] q_addr;
    reg [4:0] out_word;
    wire [H*C-1:0] can_start,qk,uv,done_pe;
    wire [16*W-1:0] k,v;
    wire [32*H-1:0] maxima [0:C-1],sums [0:C-1];
    wire [128*H-1:0] values [0:C-1];

    assign start_ready=!reset && phase==IDLE && (!start_valid || n_tokens==N);
    assign kv_ready=!reset && phase==FILL;
    assign q_ready=!reset && io==LOAD;
    assign q_index=phase==INITIAL_Q ? position : C+position;
    assign out_valid=!reset && (io==HEADER || io==EMIT);
    assign out_meta=out_valid && io==HEADER;
    assign out_last=out_valid && io==EMIT && (&out_word);
    assign out_index=slot>=C ? C+position : position;
    assign out_m=maxima[position];
    assign out_l=sums[position];
    assign out_u=io==EMIT ? values[position] : 0;

    wire kv_write=kv_ready && kv_valid;
    wire q_write=q_ready && q_valid;
    wire launch=phase==START_KEY && (&can_start);
    wire key_done=phase==RUN && (|done_pe);
    wire advance=(key_done || phase==WAIT_IO) && io==QUIET;
    wire boundary=slot==C-1 || slot==3*C-1;
    wire restart=phase==FINAL && q_write && (&q_addr);
    wire prime=phase==PRIME || (advance && !boundary) || restart;
    wire [SW-1:0] fetch_slot=(advance && !boundary) || restart ? slot+1'b1 : slot;
    wire [15:0] fetch_key=fetch_slot<C ? fetch_slot : fetch_slot-C;
    wire take_q=phase==RUN && (|qk);
    wire take_uv=phase==RUN && (|uv);
    wire extract=out_valid && ((io==HEADER && out_ready) ||
                 (io==EMIT && !(out_last && out_ready)));
    wire [4:0] extract_word=io==HEADER ? 0 : out_word+out_ready;

    cached_broadcast #(.W(W),.N(N),.F(F)) broadcast(
        .clk(clk),.reset(reset),.kv_write(kv_write),.kv_addr(fill_addr),
        .k_in(k_in),.v_in(v_in),.prime(prime),.launch(launch),
        .take_q(take_q),.take_uv(take_uv),.key_index(fetch_key),.k(k),.v(v));
    genvar c,h;
    generate
        if((W!=4 && W!=8) || N!=2*C || N>65534 || C<2 || H<1 ||
           F<W || F>64 || (128%F)!=0) begin : invalid
            unsupported_roll_configuration bad();
        end
        for(c=0;c<C;c=c+1) begin : column
            wire active=slot<C ? slot<=c : slot<=2*C+c;
            wire first=slot==0 || slot==C;
            for(h=0;h<H;h=h+1) begin : head
                localparam J=c*H+h;
                cached_pe #(.W(W)) pe(
                    .clk(clk),.reset(reset),.q_write(q_write && position==c),
                    .q_addr(q_addr),.q_in(q_in[h*16*W+:16*W]),.launch(launch && active),
                    .active(active),.first(first),.k(k),.v(v),
                    .extract(extract && position==c),.extract_word(extract_word),
                    .start_ready(can_start[J]),.qk_ready(qk[J]),
                    .uv_ready(uv[J]),.done_valid(done_pe[J]),
                    .m(maxima[c][h*32+:32]),.l(sums[c][h*32+:32]),
                    .u(values[c][h*128+:128]));
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset && phase==RUN) begin
                    if(qk[J] !== (take_q && active) || uv[J] !== (take_uv && active) ||
                       done_pe[J] !== (key_done && active)) $fatal(1,"rolling divergence");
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
            q_addr<=0; out_word<=0;
        end else begin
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
                    if(advance && boundary) begin
                        phase<=FINAL; position<=C-1; io<=HEADER;
                    end else if(advance) begin
                        slot<=slot+1'b1; phase<=START_KEY;
                        if(slot<C-1 || slot>=2*C) begin
                            position<=slot<C ? slot : slot-2*C;
                            io<=HEADER;
                        end
                    end else if(key_done) phase<=WAIT_IO;
                end
                default: ; // INITIAL_Q and FINAL use the IO sequencer below.
            endcase
            case(io)
                LOAD: if(q_write) begin
                    q_addr<=q_addr+1'b1;
                    if(&q_addr) begin
                        if(phase==FINAL) begin
                            slot<=slot+1'b1; phase<=START_KEY; io<=QUIET;
                        end else if(phase!=INITIAL_Q) io<=QUIET;
                        else if(position==C-1) begin
                            position<=0; phase<=PRIME; io<=QUIET;
                        end else position<=position+1'b1;
                    end
                end
                HEADER: if(out_ready) begin out_word<=0; io<=EMIT; end
                EMIT: if(out_ready) begin
                    out_word<=out_word+1'b1;
                    if(&out_word) begin
                        if(slot<C) io<=LOAD;
                        else if(phase==FINAL) begin
                            done<=1; phase<=IDLE; io<=QUIET;
                        end else io<=QUIET;
                    end
                end
                default: ;
            endcase
        end
    end
endmodule
