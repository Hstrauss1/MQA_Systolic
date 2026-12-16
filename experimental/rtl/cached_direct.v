`timescale 1ns/1ps
// Fixed W4/H1/C4/N8/F4 two-tile schedule with direct token banking.
// The RELAY_SRAM parameter is retained for interface compatibility only.
module cached_direct #(parameter W=4,H=1,C=4,N=2*C,F=W) (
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

    // One aligned 32x64 macro per FP16 token per tensor. K and V reads
    // are disjoint in time, so each token uses one common 64-bit return
    // bus and each column needs just one 64-bit operand register.
    wire read_k=prime || launch || (take_q && rq<30);
    wire read_v=(take_q && (&rq)) || (take_uv && !(&ru));
    wire [4:0] read_addr=prime ? 0 : (launch ? 1 :
                         (read_v ? (take_q ? 0 : ru+1'b1) : rq+2));
    wire [4:0] address=kv_write ? fill_addr[4:0] : read_addr;
    reg capture,return_v;
    always @(posedge clk) begin
        if(reset) begin capture<=0; return_v<=0; end
        else begin
            capture<=read_k || read_v;
            if(prime) return_v<=0;
            if(take_q && (&rq)) return_v<=1;
        end
    end
    wire [63:0] data[0:7];
    genvar b,c,h,d;
    generate
        if(W!=4 || H!=1 || C!=4 || N!=8 || F!=4) begin : invalid
            unsupported_direct_configuration bad();
        end
        for(b=0;b<8;b=b+1) begin : source
            // At slot t, broadcast token t to remaining prefix columns.
            // Token b goes to column c in the second half at t=b+2+c.
            wire needed=(b<C && fetch_slot==b) ||
                        (fetch_slot>=b+2 && fetch_slot<=b+5);
            wire write=kv_write && fill_addr[7:5]==b;
            wire kr=needed && read_k && !reset;
            wire vr=needed && read_v && !reset;
            wire [63:0] kd,vd;
            fakeram45_32x64 key_mem(
                .clk(clk),.ce_in(write || kr),.we_in(write),.addr_in(address),
                .wd_in(k_in),.w_mask_in(~64'd0),.rd_out(kd));
            fakeram45_32x64 value_mem(
                .clk(clk),.ce_in(write || vr),.we_in(write),.addr_in(address),
                .wd_in(v_in),.w_mask_in(~64'd0),.rd_out(vd));
            assign data[b]=return_v ? vd : kd;
`ifdef SRAM_CHECK
            integer kc,vc;
            always @(posedge clk) if(!reset) begin
                if(prime) begin kc=0; vc=0; end
                if((write && (kr || vr)) || (kr && vr))
                    $fatal(1,"direct cache collision");
                if(kr) begin
                    if(address!==kc) $fatal(1,"K address sequence");
                    kc=kc+1;
                end
                if(vr) begin
                    if(address!==vc) $fatal(1,"V address sequence");
                    vc=vc+1;
                end
                if(take_uv && (&ru) && (kc!=(needed ? 32 : 0) || vc!=(needed ? 32 : 0)))
                    $fatal(1,"direct cache read count");
            end
`endif
        end
        for(c=0;c<C;c=c+1) begin : column
            wire active=slot!=c+1;
            wire first=slot==0 || slot==c+2;
            wire [63:0] gated[0:7];
            reg [63:0] operand;
            for(d=0;d<8;d=d+1) begin : route
                // Constant incidence matrix. Impossible routes disappear
                // at elaboration. One prefix read feeds several columns.
                wire selected=(d<=c && slot==d) || (d+2+c<=9 && slot==d+2+c);
                assign gated[d]=data[d] & {64{selected}};
            end
            wire [63:0] selected_word=((gated[0]|gated[1])|(gated[2]|gated[3])) |
                                      ((gated[4]|gated[5])|(gated[6]|gated[7]));
            always @(posedge clk) if(capture && active) operand<=selected_word;
            assign k[c]=operand;
            assign v[c]=operand;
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
