// A fixed-length causal command. K and V install once, then the same two
// columns visit successively shorter query suffixes. All external words
// contain four elements per stream, independent of the arithmetic width.
module wave_array #(parameter N=8,H=2,L=4,W=4,BARRIER=0,QSTREAM=0,STRIPE=0,LEAN=0) (
    input wire clk,reset,start_valid,output wire start_ready,
    input wire kv_valid,output wire kv_ready,input wire [63:0] k_in,v_in,
    input wire q_valid,output wire q_ready,input wire [64*H-1:0] q_in,
    output wire out_valid,input wire out_ready,output wire out_meta,out_last,
    output wire [15:0] out_index,output wire [32*H-1:0] out_m,out_l,
    output wire [128*H-1:0] out_u,output wire done
);
    localparam B=128/W,S=128/L, A=$clog2(N), TAIL=131+H-1+21+B;
    localparam IDLE=0,KV=1,QUERY=2,ISSUE=3,DRAIN=4,EMIT=5;
    reg [2:0] phase;
    reg [15:0] pos,base,filled;
    reg [4:0] word_index;
    reg [8:0] gap;
    reg [4:0] cursor;
    reg header;
    wire [H-1:0] complete;
    wire slot=phase==ISSUE && gap==0;
    wire launch=slot && pos<filled;
    wire put_kv=kv_valid && kv_ready;
    wire put_q=q_valid && q_ready;
    assign start_ready=!reset && phase==IDLE;
    assign kv_ready=!reset && phase==KV;
    assign q_ready=!reset && (phase==QUERY || (QSTREAM && phase==ISSUE && filled<N));
    assign out_valid=!reset && phase==EMIT;
    assign out_meta=out_valid && header;
    assign out_last=out_valid && !header && (&word_index);
    assign out_index=pos;
    assign done=out_last && out_ready && pos==N-1;
    // The first repeated query must finish its 128 serial Q reads. This
    // bound also protects the earlier M,L and numerator writes. Issuance
    // stays aligned to an even number of clocks for parity banking.
    wire [15:0] left=N-base-2;
    wire [15:0] turn=BARRIER ? TAIL : (left<L ? 128-(left-1)*S : S);
    always @(posedge clk) begin
        if(reset) begin phase<=IDLE; base<=0; pos<=0; filled<=0; word_index<=0; gap<=0; cursor<=0; header<=0; end
        else case(phase)
            IDLE: if(start_valid) begin
                phase<=KV; pos<=0; filled<=0; base<=0; word_index<=0; cursor<=0; gap<=0; header<=0;
            end
            KV: if(put_kv) begin
                word_index<=word_index+1'b1;
                if(&word_index) begin
                    if(pos==N-1) begin pos<=0; phase<=QUERY; end
                    else pos<=pos+1'b1;
                end
            end
            QUERY,ISSUE: begin
                // Each Q bank becomes eligible as soon as its last word
                // commits. A missing row consumes a slot without launching
                // work. The circulating design keeps K moving during gaps.
                if(put_q) begin
                    word_index<=word_index+1'b1;
                    if(&word_index) begin
                        filled<=filled+1'b1;
                        if(QSTREAM || filled==N-1) phase<=ISSUE;
                    end
                end
                if(phase==ISSUE && !slot) gap<=gap-1'b1;
                if(slot) begin
                    cursor<=cursor==L-1 ? 0 : cursor+1'b1;
                    if(!launch) gap<=S-1;
                    else if(pos!=N-1) begin gap<=S-1; pos<=pos+1'b1; end
                    else if(base==N-2) phase<=DRAIN;
                    else begin base<=base+2; pos<=base+2; gap<=turn-1'b1; end
                end
            end
            DRAIN: if(complete[H-1]) begin phase<=EMIT; pos<=0; word_index<=0; header<=1; end
            EMIT: if(out_ready) begin
                if(header) header<=0;
                else if(out_last) begin
                    if(done) phase<=IDLE;
                    else begin header<=1; pos<=pos+1'b1; word_index<=0; end
                end else word_index<=word_index+1'b1;
            end
        endcase
    end

    // Each context consumes 128 consecutive elements. Read each SRAM
    // once per four elements. By default the first query installs K in a
    // circulating delay line. STRIPE reads K directly from the same SRAMs.
    wire [L-1:0] busy,cold,fetch;
    wire [15:0] qid[0:L-1],bid[0:L-1];
    wire [6:0] offset[0:L-1];
    wire [64*H-1:0] qrow[0:N-1];
    wire [63:0] krow[0:N-1];
    wire [N-1:0] qread,kread;
    wire [32*L-1:0] kstream;
    wire [16*H*L-1:0] qstream;
    wire [16*L-1:0] tq,tk;
    reg [L-1:0] stream_valid;
    genvar i,j,h;
    generate
    if(N<4 || (N&(N-1))!=0 || L>W || L<1 || 128%L || (W!=4 && W!=8 && W!=16))
        unsupported_wave_array bad();
    if(STRIPE && (L!=4 || N<8)) unsupported_key_striping bad_stripe();
    if(LEAN && (!STRIPE || W!=4)) unsupported_lean_array bad_lean();
    for(i=0;i<L;i=i+1) begin : context_lane
        localparam PREV=(i+L-1)%L;
        reg [6:0] index;
        reg [15:0] q_hold,k_hold,q_tag,k_tag;
        wire new_wave=launch && cursor==i;
        assign busy[i]=new_wave || index!=0;
        assign offset[i]=index;
        assign qid[i]=new_wave ? pos : q_hold;
        assign bid[i]=new_wave ? base : k_hold;
        assign cold[i]=qid[i]==bid[i];
        assign fetch[i]=busy[i] && index[1:0]==0;
        reg [1:0] chunk;
        reg [64*H-1:0] qbuf;
        reg [127:0] kbuf;
        reg new_key;
        wire [64*H-1:0] qw=chunk==0 ? qrow[q_tag[A-1:0]] : qbuf;
        reg [A-1:0] read_pair;
        wire [A-1:0] pair_bank=STRIPE ? read_pair : k_tag[A-1:0];
        wire [127:0] kw=chunk==0 ? {krow[pair_bank+1'b1],krow[pair_bank]} : kbuf;
        wire [31:0] kvect={kw[64+16*chunk+:16],kw[16*chunk+:16]};
        if(STRIPE) begin : direct
            // Save the selected bank with its synchronous read response.
            always @(posedge clk) if(fetch[i])
                read_pair <= (bid[i] & 16'hfff8) | {index[6:5],1'b0};
            assign kstream[32*i+:32]=kvect;
        end else begin : circulating
            wire [31:0] delayed;
            score_boundary_delay #(.WIDTH(32),.DELAY(S)) relay(
                clk,reset,kstream[32*PREV+:32],delayed);
            assign kstream[32*i+:32]=new_key && stream_valid[i] ? kvect : delayed;
        end
        assign tq[16*i+:16]=q_tag;
        assign tk[16*i+:16]=k_tag;
        for(h=0;h<H;h=h+1) begin : heads
            assign qstream[(i*H+h)*16+:16]=qw[h*64+16*chunk+:16];
        end
        always @(posedge clk) begin
            if(reset) begin index<=0; stream_valid[i]<=0; end
            else begin
                stream_valid[i]<=busy[i];
                if(busy[i]) begin
                    index<=index+1'b1;
                    q_tag<=qid[i]; k_tag<=bid[i]; chunk<=index[1:0]; new_key<=cold[i];
                    if(new_wave) begin q_hold<=pos; k_hold<=base; end
                end
                if(stream_valid[i] && chunk==0) begin qbuf<=qw; if(STRIPE || new_key) kbuf<=kw; end
            end
        end
`ifdef SRAM_CHECK
        always @(posedge clk) if(!reset && new_wave && index!=0) $fatal(1,"busy context");
`endif
    end
    for(j=0;j<N;j=j+1) begin : store
        reg [4:0] qa,ka;
        reg qr,kr;
        integer a;
        always @* begin
            // A group of eight banks holds four key pairs. Exchange the
            // pair number with the 32-element segment number. Queries start
            // at least 32 cycles apart, so active reads use distinct segments.
            qa=word_index; ka=STRIPE ? {pos[2:1],word_index[2:0]} : word_index; qr=0; kr=0;
            for(a=0;a<L;a=a+1) begin
                if(fetch[a] && qid[a]==j) begin qa=offset[a][6:2]; qr=1; end
                if(STRIPE) begin
                    if(fetch[a] && (bid[a]>>3)==(j/8) && offset[a][6:5]==((j/2)%4)) begin
                        ka={bid[a][2:1],offset[a][4:2]}; kr=1;
                    end
                end else if(fetch[a] && cold[a] && bid[a]==(j/2)*2) begin ka=offset[a][6:2]; kr=1; end
            end
        end
        assign qread[j]=qr;
        assign kread[j]=kr;
        wire wk=put_kv && (STRIPE ? ((pos>>3)==(j/8) && {word_index[4:3],pos[0]}==(j%8)) : pos==j);
        wire wq=put_q && filled==j;
        fakeram45_32x64 keys(clk,!reset && (kr || wk),wk,ka,k_in,64'hffffffffffffffff,krow[j]);
        for(h=0;h<H;h=h+1) begin : qbanks
            fakeram45_32x64 queries(clk,!reset && (qr || wq),wq,qa,q_in[h*64+:64],
                64'hffffffffffffffff,qrow[j][h*64+:64]);
        end
    end
    endgenerate
    wire [2*H-1:0] valid;
    wire [64*H-1:0] score;
    wire [32*H-1:0] qi,ki;
    interleaved_scores #(.H(H),.C(2),.L(L)) bottom(clk,reset,stream_valid,tq,tk,qstream,kstream,
        valid,score,qi,ki);

    // Read each V beat only at head zero. Its registered copy travels
    // down the column one head per clock.
    wire [16*W-1:0] value0[0:H-1],value1[0:H-1];
    wire [H-1:0] get0,get1;
    wire [4:0] beat0[0:H-1],beat1[0:H-1];
    wire [15:0] key0[0:H-1],key1[0:H-1];
    wave_values #(.N(N),.W(W)) vs(clk,reset,put_kv,pos,word_index,v_in,
        get0[0],get1[0],key0[0],key1[0],beat0[0],beat1[0],value0[0],value1[0]);

    // External result width stays fixed at four words per head.
    localparam R=W/4;
    wire extract=out_valid && out_ready && (header || (!out_last && word_index%R==R-1));
    wire [4:0] next_word=header ? 0 : word_index+1'b1;
    reg fresh;
    always @(posedge clk) fresh<=!reset && extract;

    generate for(h=0;h<H;h=h+1) begin : row
        localparam J=2*h;
        if(h>0) begin : down
            score_boundary_delay #(.WIDTH(16*W),.DELAY(1)) v0(clk,reset,value0[h-1],value0[h]);
            score_boundary_delay #(.WIDTH(16*W),.DELAY(1)) v1(clk,reset,value1[h-1],value1[h]);
        end
        wire [15:0] mq,mk,wq,wk;
        wire [4:0] wb;
        wire expected_meta,commit,restore;
        wire [31:0] final_m,final_l;
        wire [32*W-1:0] result,incoming;
        assign complete[h]=commit && wq==N-1 && wk==N-1 && wb==B-1;
        if(LEAN) begin : shared
            lean_upper #(.N(N)) vpu(clk,reset,valid[J+:2],score[32*J+:64],qi[16*J+:16],ki[16*J+:16],
                value0[h],value1[h],extract,pos,next_word,get0[h],get1[h],key0[h],key1[h],
                beat0[h],beat1[h],restore,commit,expected_meta,mq,mk,wq,wk,wb,final_m,final_l,
                result,out_m[32*h+:32],out_l[32*h+:32],incoming);
        end else begin : separate
        wire [15:0] q0=qi[16*J+:16],k0=ki[16*J+:16];
        wire [32:0] second;
        wire [31:0] score1;
        // Adjacent bottom results are one cycle apart. Delay the second
        // result eight more clocks for the first VPU's scalar state.
        score_boundary_delay #(.WIDTH(65),.DELAY(8)) align_second(clk,reset,
            {valid[J+1],qi[16*(J+1)+:16],ki[16*(J+1)+:16],score[32*(J+1)+:32]},
            {second,score1});
        wire [32:0] first_req;
        score_boundary_delay #(.WIDTH(33),.DELAY(8)) lead(clk,reset,
            {valid[J],q0,k0},first_req);
        reg [15:0] running_q,running_k;
        reg [4:0] address;
        wire [15:0] rq=first_req[32] ? first_req[31:16] : running_q;
        assign key0[h]=first_req[32] ? first_req[15:0] : running_k;
        assign beat0[h]=address;
        assign get0[h]=first_req[32] || address!=0;
        always @(posedge clk) begin
            if(reset) address<=0;
            else if(get0[h]) begin
                running_q<=rq; running_k<=key0[h];
                address<=address==B-1 ? 0 : address+1'b1;
            end
        end
        wire [15:0] rq1;
        wire read1;
        wire [15:0] next_key=key0[h]+1'b1;
        score_boundary_delay #(.WIDTH(38),.DELAY(9)) follow(clk,reset,
            {get0[h],rq,next_key,beat0[h]}, {read1,rq1,key1[h],beat1[h]});
        assign get1[h]=read1 && key1[h]<=rq1;
        score_boundary_delay #(.WIDTH(33),.DELAY(1)) mark(clk,reset,
            {read1 && beat1[h]==0,rq1,key1[h]}, {expected_meta,mq,mk});
        score_boundary_delay #(.WIDTH(38),.DELAY(4)) tag(clk,reset,
            {read1,rq1,key1[h],beat1[h]}, {commit,wq,wk,wb});
        wire [31:0] m0,l0,m1,l1,prior_m,prior_l;
        reg [31:0] maxima[0:N-1],sums[0:N-1];
        wire ready0,ready1,meta0,meta1,take0,take1,send0,send1;
        wire [32*W-1:0] u0,u1,link,bypass;
        assign result=wk>wq ? bypass : u1;
        assign restore=get0[h] && key0[h]!=0;
        wire [4:0] read_beat=extract ? next_word/R : beat0[h];
        wave_carry #(.N(N),.W(W)) carry(clk,reset,restore || extract,
            extract ? pos : rq,read_beat,commit,wq,wb,result,incoming);
        fast_vpu #(.LANES(W)) left_unit(
            clk,reset,valid[J],k0==0,score[32*J+:32],maxima[q0[A-1:0]],sums[q0[A-1:0]],
            incoming,value0[h],ready0,take0,send0,u0,meta0,m0,l0);
        // Data follows metadata. Only six clocks of vector storage are
        // needed between the first VPU output and the second VPU input.
        score_boundary_delay #(.WIDTH(32*W),.DELAY(6)) transport(clk,reset,u0,link);
        wire use_right=second[15:0]<=second[31:16];
        fast_vpu #(.LANES(W)) right_unit(
            clk,reset,meta0 && use_right,1'b0,score1,m0,l0,link,value1[h],
            ready1,take1,send1,u1,meta1,m1,l1);
        score_boundary_delay #(.WIDTH(32*W),.DELAY(3)) masked_vector(clk,reset,link,bypass);
        score_boundary_delay #(.WIDTH(64),.DELAY(9)) masked_meta(clk,reset,{m0,l0},{prior_m,prior_l});
        assign final_m=mk>mq ? prior_m : m1;
        assign final_l=mk>mq ? prior_l : l1;
        always @(posedge clk) if(expected_meta) begin
            maxima[mq[A-1:0]]<=final_m; sums[mq[A-1:0]]<=final_l;
        end
        assign out_m[32*h+:32]=maxima[pos[A-1:0]];
        assign out_l[32*h+:32]=sums[pos[A-1:0]];
`ifdef SRAM_CHECK
        wire req0_delay,req1_delay,sent0;
        score_boundary_delay #(.WIDTH(1),.DELAY(1)) ck0(clk,reset,get0[h],req0_delay);
        score_boundary_delay #(.WIDTH(1),.DELAY(1)) ck1(clk,reset,get1[h],req1_delay);
        score_boundary_delay #(.WIDTH(1),.DELAY(4)) ck2(clk,reset,get0[h],sent0);
        always @(posedge clk) if(!reset) begin
            if(valid[J] && (!ready0 || q0<k0)) $fatal(1,"bad lower arrival");
            if(meta0!==second[32] || (meta0 && use_right && !ready1)) $fatal(1,"score alignment");
            if(first_req[32] && address!=0) $fatal(1,"overlap");
            if(take0!==req0_delay || take1!==req1_delay || send0!==sent0) $fatal(1,"beat alignment");
            if(meta1!==(expected_meta && mk<=mq)) $fatal(1,"metadata alignment");
            if(send1!==(commit && wk<=wq)) $fatal(1,"output alignment");
            if(commit && ^result===1'bx) $fatal(1,"unknown write");
        end
`endif
        end
        reg [32*W-1:0] held;
        always @(posedge clk) if(fresh) held<=incoming;
        wire [32*W-1:0] output_row=fresh ? incoming : held;
        assign out_u[128*h+:128]=header ? 0 : output_row[128*(word_index%R)+:128];
    end endgenerate
endmodule
