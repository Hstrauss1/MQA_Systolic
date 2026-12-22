`timescale 1ns/1ps
// Fixed T=4, H=2, d=128 fused tiled comparison engine. Baseline only.
// Two work slots per head retain Q and running state while advancing over
// the relevant keys. Shared KV cache, four FP16 products with FP32 partial
// sums per site, four FP32 VPU lanes per site. The same external division
// consumes (numerator, denominator) in both physical experiments.
//
// K and Q beat b holds elements b+32*j, V and U hold 4*b+j. Low bits
// are position/head/lane zero. Inputs are supplied on every requested
// edge and the output consumer accepts two heads of four FP32 words.
// All ports are synchronous with no backpressure.
module kvbase(
    input wire clk,reset,start,causal,decode,
    input wire [127:0] q_in,k_in,v_in,
    output wire ready,done,load,pass_idx,
    output wire [4:0] kv_addr,
    output wire q_en,output wire [1:0] q_tag,output wire [4:0] q_idx,
    output wire out_valid,output wire [1:0] out_tag,output wire [4:0] out_idx,
    output wire [255:0] u_out,output wire [63:0] m_out,l_out
);
    localparam IDLE=0,FILL=1,RUN=2,LAUNCH=3,FINISH=4;
    reg [2:0] phase,slot;
    reg [6:0] age;
    reg mask,one;
    reg [4:0] vi,ui;

    // Causal jobs per head and slot. The two sides of the comparison
    // use exactly the same order within each query.
    // slot      0       1       2       3       4
    // site A  Q0 K0   Q3 K0   Q3 K1   Q3 K2   Q3 K3
    // site B  Q2 K0   Q2 K1   Q2 K2   Q1 K0   Q1 K1
    // Dense runs two ordinary 2x4 tiles. Decode runs Q3 on site A.
    function [1:0] qid;
        input [2:0] s;
        input side,triangular,single;
        begin
            if(single) qid=3;
            else if(!triangular) qid={s[2],side};
            else qid=side ? (s<3 ? 2 : 1) : (s==0 ? 0 : 3);
        end
    endfunction
    function [1:0] kid;
        input [2:0] s;
        input side,triangular,single;
        begin
            if(single || !triangular) kid=s[1:0];
            else kid=side ? (s<3 ? s : s-3) : (s==0 ? 0 : s-1);
        end
    endfunction
    wire last=slot==(one ? 3 : (mask ? 4 : 7));
    wire launch=(phase==FILL && age==69) || phase==LAUNCH;
    wire prefetch=(phase==FILL) || (phase==RUN && !last);
    wire [2:0] next_slot=phase==FILL ? 0 : slot+3'd1;
    wire [1:0] cq[0:1],ck[0:1],nq[0:1],nk[0:1];
    wire [1:0] reload,final_step;
    wire [3:0] can_start,uv,write_u,finished;
    wire read_vec=launch || (uv[0] && vi!=31);
    wire [4:0] vec_addr=launch ? 5'd0 : vi+5'd1;
    wire dot_read=prefetch && age[6:5]==1;
    wire [4:0] word_idx=age[4:0];
    assign ready=!reset && phase==IDLE;
    assign done=phase==FINISH;
    assign load=phase==FILL && age<64;
    assign pass_idx=age[5];
    assign kv_addr=word_idx;
    assign q_en=prefetch && age<64 && reload[age[5]];
    assign q_tag=nq[age[5]];
    assign q_idx=word_idx;

    always @(posedge clk) begin
        if(reset) begin
            phase<=IDLE; age<=0; slot<=0; mask<=0; one<=0; vi<=0; ui<=0;
        end else begin
            if(uv[0]) vi<=vi+1'b1;
            if(write_u[0]) ui<=ui+1'b1;
            case(phase)
                IDLE: if(start) begin
                    mask<=causal; one<=decode; age<=0; slot<=0; phase<=FILL;
                end
                FILL,LAUNCH: if(launch) begin
                    vi<=0; ui<=0; age<=0; phase<=RUN;
                end else age<=age+1'b1;
                RUN: if(finished[0]) begin
                    slot<=slot+1'b1;
                    phase<=last ? FINISH : LAUNCH;
                end else age<=age+1'b1;
                default: phase<=IDLE;
            endcase
        end
    end

    wire [63:0] keys[0:3],vals[0:3];
    wire [255:0] result[0:1];
    wire [63:0] peak[0:1],den[0:1];
    genvar b,c,h;
    generate
        for(b=0;b<4;b=b+1) begin: kv
            wire fill=load && pass_idx==(b/2);
            wire kr=dot_read && (nk[0]==b || (!one && nk[1]==b));
            wire vr=read_vec && (ck[0]==b || (!one && ck[1]==b));
            fakeram45_32x64 ks(
                .clk(clk),.ce_in(!reset && (kr || fill)),.we_in(fill),
                .addr_in(word_idx),.wd_in(k_in[(b%2)*64+:64]),
                .w_mask_in(~64'd0),.rd_out(keys[b]));
            fakeram45_32x64 vs(
                .clk(clk),.ce_in(!reset && (vr || fill)),.we_in(fill),
                .addr_in(fill ? word_idx : vec_addr),.wd_in(v_in[(b%2)*64+:64]),
                .w_mask_in(~64'd0),.rd_out(vals[b]));
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset && fill && (kr || vr))
                $fatal(1,"KV read/write collision");
`endif
        end
        for(c=0;c<2;c=c+1) begin: site
            wire active=c==0 || !one;
            assign cq[c]=qid(slot,c!=0,mask,one);
            assign ck[c]=kid(slot,c!=0,mask,one);
            assign nq[c]=qid(next_slot,c!=0,mask,one);
            assign nk[c]=kid(next_slot,c!=0,mask,one);
            assign reload[c]=active && (phase==FILL || cq[c]!=nq[c]);
            assign final_step[c]=ck[c]==(mask && !one ? cq[c] : 2'd3);
            wire first=ck[c]==0;
            wire qw=q_en && age[5]==c;
            wire qr=dot_read && active && !qw;
            wire ur=read_vec && active && !first;
            wire uw=write_u[2*c] && !final_step[c];
            reg bypass,return_vec;
            reg [63:0] val;
            always @(posedge clk) begin
                bypass<=qw;
                return_vec<=!reset && active && read_vec;
                if(return_vec) val<=vals[ck[c]];
            end
            for(h=0;h<2;h=h+1) begin: head
                localparam J=c*2+h;
                wire [63:0] q_word;
                wire [127:0] u_word,y;
                wire [31:0] score,m,l;
                reg [63:0] q_hold;
                reg [127:0] prior;
                always @(posedge clk) begin
                    if(qw) q_hold<=q_in[64*h+:64];
                    if(return_vec && !first) prior<=u_word;
                end
                fakeram45_32x64 qs(
                    .clk(clk),.ce_in(!reset && (qw || qr)),.we_in(qw),
                    .addr_in(word_idx),.wd_in(q_in[64*h+:64]),
                    .w_mask_in(~64'd0),.rd_out(q_word));
                for(b=0;b<2;b=b+1) begin: accum
                    fakeram45_32x64 us(
                        .clk(clk),.ce_in(!reset && (ur || uw)),.we_in(uw),
                        .addr_in(uw ? ui : vec_addr),.wd_in(y[64*b+:64]),
                        .w_mask_in(~64'd0),.rd_out(u_word[64*b+:64]));
                end
                kvbase_dot dot(
                    .clk(clk),.reset(reset),.fetch(dot_read && active),.beat(word_idx),
                    .q(bypass ? q_hold : q_word),.k(keys[nk[c]]),.score(score));
                score_vpu #(.LANES(4)) vpu(
                    .clk(clk),.reset(reset),.start_valid(launch && active),
                    .start_ready(can_start[J]),.first(first),.score(score),
                    .m_in(m),.l_in(l),.uv_valid(1'b1),.uv_ready(uv[J]),
                    .u_in(prior),.v(val),.u_valid(write_u[J]),.u_ready(1'b1),
                    .u_out(y),.done_valid(finished[J]),.done_ready(1'b1),
                    .m_out(m),.l_out(l));
                assign result[c][128*h+:128]=y;
                assign peak[c][32*h+:32]=m;
                assign den[c][32*h+:32]=l;
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset && active) begin
                    if(ur && uw) $fatal(1,"U 1RW collision");
                    if(launch && (!can_start[J] || ^score===1'bx))
                        $fatal(1,"score or launch invalid");
                    if(uv[J] && (^val===1'bx || (!first && ^prior===1'bx)))
                        $fatal(1,"VPU read undefined");
                    if(write_u[J] && ^y===1'bx) $fatal(1,"undefined update");
                    if({uv[J],write_u[J],finished[J]}!=={uv[0],write_u[0],finished[0]})
                        $fatal(1,"VPU skew");
                end
`endif
            end
        end
    endgenerate

    // VPUs produce one word every other cycle. Delay the second site
    // one cycle to pack both words onto the same two-head output port.
    reg buffered;
    reg [255:0] held;
    reg [4:0] held_idx;
    wire send_a=write_u[0] && final_step[0];
    wire send_b=write_u[2] && final_step[1];
    always @(posedge clk) begin
        buffered<=!reset && send_b;
        if(send_b) begin held<=result[1]; held_idx<=ui; end
    end
    assign out_valid=send_a || buffered;
    assign out_tag=cq[buffered];
    assign out_idx=buffered ? held_idx : ui;
    assign u_out=buffered ? held : result[0];
    assign m_out=peak[buffered];
    assign l_out=den[buffered];
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset && send_a && buffered)
        $fatal(1,"output conflict");
`endif
endmodule

// Four SIMD products per clock. Pair reduction reuses the same adders.
// The four 32-element partial sums differ in summation order from a
// serial 128-element dot. The checker mirrors this FP32 rounding order.
module kvbase_dot(
    input wire clk,reset,fetch,input wire [4:0] beat,
    input wire [63:0] q,k,output wire [31:0] score
);
    function [31:0] widen;
        input [15:0] x;
        reg [10:0] f;
        reg [7:0] e;
        integer i;
        begin
            f={1'b0,x[9:0]};
            e={3'b0,x[14:10]}+8'd112;
            if(x[14:10]==0) begin
                e=113;
                for(i=0;i<10;i=i+1)
                    if(!f[10]) begin f=f<<1; e=e-1'b1; end
                if(x[9:0]==0) e=0;
            end else if(&x[14:10]) e=255;
            widen={x[15],e,f[9:0],13'b0};
        end
    endfunction
    reg [2:0] valid,first,last;
    reg pair,merge;
    reg [63:0] x,y;
    reg [31:0] prod[0:3],acc[0:3];
    always @(posedge clk) begin
        valid<=reset ? 0 : {valid[1:0],fetch};
        first<={first[1:0],fetch && beat==0};
        last<={last[1:0],fetch && beat==31};
        if(valid[0]) begin x<=q; y<=k; end
        pair<=!reset && valid[2] && last[2];
        merge<=!reset && pair;
    end
    genvar n;
    generate for(n=0;n<4;n=n+1) begin: lane
        wire [31:0] p,sum;
        wire [31:0] lhs=valid[2] && first[2] ? 32'd0 : acc[n];
        wire [31:0] rhs=pair ? acc[n^1] : merge ? acc[2] : prod[n];
        fp32_mul mul(widen(x[16*n+:16]),widen(y[16*n+:16]),p);
        fp32_add add(lhs,rhs,sum);
        always @(posedge clk) begin
            if(valid[1]) prod[n]<=p;
            if(valid[2] || (pair && (n==0 || n==2)) || (merge && n==0))
                acc[n]<=sum;
        end
    end endgenerate
    assign score=acc[0];
endmodule
