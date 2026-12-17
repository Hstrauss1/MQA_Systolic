// One command computes eight consecutive queries at the end of a sequence
// of complete 8-row KV pages. Refill the same 16 K/V banks on each page.
// Each query and its (m,l,u) stay resident until the final diagonal page.
module paged_wave(
    input wire clk,reset,start_valid,output wire start_ready,input wire [15:0] pages,
    input wire kv_valid,output wire kv_ready,input wire [63:0] k_in,v_in,
    input wire q_valid,output wire q_ready,input wire [63:0] q_in,
    output wire out_valid,input wire out_ready,output wire out_meta,out_last,
    output wire [15:0] out_index,output wire [31:0] out_m,out_l,
    output wire [127:0] out_u,output wire done
);
    localparam IDLE=0,KV=1,QUERY=2,ISSUE=3,DRAIN=4,EMIT=5;
    reg [2:0] phase,pos,base;
    reg [3:0] filled;
    reg [4:0] word_index;
    reg [6:0] gap;
    reg [1:0] cursor;
    reg [15:0] remaining;
    reg first,header;
    wire diagonal=remaining==1;
    wire slot=phase==ISSUE && gap==0;
    wire launch=slot && pos<filled;
    wire put_kv=kv_valid && kv_ready;
    wire put_q=q_valid && q_ready;
    wire complete;
    assign start_ready=!reset && phase==IDLE && (!start_valid || pages!=0);
    assign kv_ready=!reset && phase==KV;
    assign q_ready=!reset && (phase==QUERY || (phase==ISSUE && filled<8));
    assign out_valid=!reset && phase==EMIT;
    assign out_meta=out_valid && header;
    assign out_last=out_valid && !header && (&word_index);
    assign out_index={13'd0,pos};
    assign done=out_last && out_ready && pos==7;

    always @(posedge clk) begin
        if(reset) begin
            phase<=IDLE; base<=0; pos<=0; filled<=0; word_index<=0;
            gap<=0; cursor<=0; header<=0; first<=1; remaining<=0;
        end else case(phase)
            IDLE: if(start_valid && start_ready) begin
                phase<=KV; pos<=0; filled<=0; base<=0; word_index<=0;
                cursor<=0; gap<=0; header<=0; first<=1; remaining<=pages;
            end
            KV: if(put_kv) begin
                word_index<=word_index+1'b1;
                if(&word_index) begin
                    pos<=pos+1'b1;
                    if(pos==7) phase<=first ? QUERY : ISSUE;
                end
            end
            QUERY,ISSUE: begin
                if(put_q) begin
                    word_index<=word_index+1'b1;
                    if(&word_index) begin filled<=filled+1'b1; phase<=ISSUE; end
                end
                if(phase==ISSUE && !slot) gap<=gap-1'b1;
                if(slot) begin
                    cursor<=cursor+1'b1;
                    if(!launch) gap<=31;
                    else if(pos!=7) begin gap<=31; pos<=pos+1'b1; end
                    else if(base==6) phase<=DRAIN;
                    else begin
                        base<=base+2;
                        pos<=diagonal ? base+2 : 0;
                        // The diagonal's final two queries need a 96-clock
                        // turn to finish the previous 128 serial Q reads.
                        gap<=diagonal && base==4 ? 95 : 31;
                    end
                end
            end
            DRAIN: if(complete) begin
                pos<=0; word_index<=0; gap<=0; cursor<=0; base<=0;
                if(diagonal) begin phase<=EMIT; header<=1; end
                else begin phase<=KV; first<=0; remaining<=remaining-1'b1; end
            end
            EMIT: if(out_ready) begin
                if(header) header<=0;
                else if(out_last) begin
                    if(done) phase<=IDLE;
                    else begin header<=1; pos<=pos+1'b1; word_index<=0; end
                end else word_index<=word_index+1'b1;
            end
        endcase
    end

    // Four staggered serial MAC contexts, reading synchronous single-port
    // K words from a distinct segment pair at each simultaneous request.
    wire [3:0] fetch;
    wire [2:0] qid[0:3],bid[0:3];
    wire [6:0] offset[0:3];
    wire [63:0] qrow[0:7],krow[0:7];
    wire [7:0] qread,kread;
    wire [127:0] kstream;
    wire [63:0] qstream,tq,tk;
    reg [3:0] stream_valid;
    genvar i,j;
    generate for(i=0;i<4;i=i+1) begin : context_lane
        reg [6:0] index;
        reg [2:0] q_hold,k_hold,q_tag,k_tag;
        wire new_wave=launch && cursor==i;
        wire busy=new_wave || index!=0;
        assign offset[i]=index;
        assign qid[i]=new_wave ? pos : q_hold;
        assign bid[i]=new_wave ? base : k_hold;
        assign fetch[i]=busy && index[1:0]==0;
        reg [1:0] chunk;
        reg [63:0] qbuf;
        reg [127:0] kbuf;
        reg [2:0] pair_bank;
        wire [63:0] qw=chunk==0 ? qrow[q_tag] : qbuf;
        wire [127:0] kw=chunk==0 ? {krow[pair_bank+1'b1],krow[pair_bank]} : kbuf;
        assign kstream[32*i+:32]={kw[64+16*chunk+:16],kw[16*chunk+:16]};
        assign tq[16*i+:16]={13'd0,q_tag};
        assign tk[16*i+:16]={13'd0,k_tag};
        assign qstream[i*16+:16]=qw[16*chunk+:16];
        always @(posedge clk) begin
            if(reset) begin index<=0; stream_valid[i]<=0; end
            else begin
                stream_valid[i]<=busy;
                if(fetch[i]) pair_bank<={index[6:5],1'b0};
                if(busy) begin
                    index<=index+1'b1;
                    q_tag<=qid[i]; k_tag<=bid[i]; chunk<=index[1:0];
                    if(new_wave) begin q_hold<=pos; k_hold<=base; end
                end
                if(stream_valid[i] && chunk==0) begin qbuf<=qw; kbuf<=kw; end
            end
        end
`ifdef SRAM_CHECK
        always @(posedge clk) if(!reset && new_wave && index!=0) $fatal(1,"busy context");
`endif
    end
    for(j=0;j<8;j=j+1) begin : store
        reg [4:0] qa,ka;
        reg qr,kr;
        integer a;
        always @* begin
            qa=word_index; ka={pos[2:1],word_index[2:0]}; qr=0; kr=0;
            for(a=0;a<4;a=a+1) begin
                if(fetch[a] && qid[a]==j) begin qa=offset[a][6:2]; qr=1; end
                if(fetch[a] && offset[a][6:5]==j/2) begin
                    ka={bid[a][2:1],offset[a][4:2]}; kr=1;
                end
            end
        end
        assign qread[j]=qr;
        assign kread[j]=kr;
        wire wk=put_kv && {word_index[4:3],pos[0]}==j;
        wire wq=put_q && filled==j;
        fakeram45_32x64 keys(clk,!reset && (kr || wk),wk,ka,k_in,64'hffffffffffffffff,krow[j]);
        fakeram45_32x64 queries(clk,!reset && (qr || wq),wq,qa,q_in,64'hffffffffffffffff,qrow[j]);
`ifdef SRAM_CHECK
        always @(posedge clk) if(!reset && ((kr && wk) || (qr && wq))) $fatal(1,"bank collision");
`endif
    end endgenerate

    wire [1:0] valid;
    wire [63:0] score;
    wire [31:0] qi,ki;
    interleaved_scores #(.H(1),.C(2),.L(4)) bottom(clk,reset,stream_valid,tq,tk,qstream,kstream,
        valid,score,qi,ki);
    wire [63:0] v0,v1;
    wire get0,get1;
    wire [4:0] beat0,beat1;
    wire [15:0] key0,key1;
    wave_values #(.N(8),.W(4)) vs(clk,reset,put_kv,out_index,word_index,v_in,
        get0,get1,key0,key1,beat0,beat1,v0,v1);
    wire extract=out_valid && out_ready && (header || !out_last);
    wire [4:0] next_word=header ? 0 : word_index+1'b1;
    reg fresh;
    reg [127:0] held;
    wire [15:0] mq,mk,wq,wk;
    wire [4:0] wb;
    wire expected_meta,commit,restore;
    wire [31:0] final_m,final_l;
    wire [127:0] result,incoming;
    assign complete=commit && wq==7 && wk==7 && wb==31;
    paged_upper vpu(clk,reset,first,diagonal,valid,score,qi[15:0],ki[15:0],
        v0,v1,extract,out_index,next_word,get0,get1,key0,key1,beat0,beat1,
        restore,commit,expected_meta,mq,mk,wq,wk,wb,final_m,final_l,result,out_m,out_l,incoming);
    always @(posedge clk) begin
        fresh<=!reset && extract;
        if(fresh) held<=incoming;
    end
    assign out_u=header ? 0 : (fresh ? incoming : held);
endmodule

// Lean upper unit with the start-of-sequence and diagonal flags held
// through drain. Local key zero starts a fresh accumulation only on page
// zero. The identity update is legal only on the final diagonal.
module paged_upper #(parameter N=8)(
    input wire clk,reset,first,diagonal,
    input wire [1:0] valid,input wire [63:0] score,
    input wire [15:0] query,base,
    input wire [63:0] v0,v1,
    input wire extract,input wire [15:0] pos,input wire [4:0] next_word,
    output wire get0,get1,output wire [15:0] key0,key1,
    output wire [4:0] beat0,beat1,
    output wire restore,commit,expected_meta,
    output wire [15:0] mq,mk,wq,wk,output wire [4:0] wb,
    output wire [31:0] final_m,final_l,output wire [127:0] result,
    output wire [31:0] emit_m,emit_l,output wire [127:0] incoming
);
    localparam A=$clog2(N);
    reg [20:0] phase;
    reg [31:0] maxima[0:N-1],sums[0:N-1];
    reg [A-1:0] q,k,q_read,k_read,q_value,k_value,q_write,k_write;
    reg [4:0] rd,col,wr;
    reg [31:0] second;
    wire [31:0] scale;
    wire replace;
    always @(posedge clk) begin
        if(reset) begin phase<=0; rd<=0; col<=0; wr<=0; end
        else begin
            phase<={phase[19:0],valid[0]};
            if(valid[0]) begin q<=query; k<=base; end
            if(valid[1]) second<=score[63:32];
            if(phase[13]) begin q_read<=q; k_read<=k; end
            if(phase[16]) begin q_value<=q; k_value<=k; end
            if(phase[20]) begin q_write<=q; k_write<=k; end
            if(get0) rd<=rd+1'b1;
            if(phase[16] || col!=0) col<=col+1'b1;
            if(commit) wr<=wr+1'b1;
            if(expected_meta) begin maxima[q]<=final_m; sums[q]<=final_l; end
        end
    end
    assign expected_meta=phase[17];
    assign mq=q;
    assign mk=k+1'b1;
    wire masked=diagonal && q==k;
    lean_scalar shared_unit(clk,valid[0] || phase[8],valid[0] && first && base==0,phase[8] && masked,
        valid[0] ? score[31:0] : second,
        valid[0] ? maxima[query[A-1:0]] : final_m,
        valid[0] ? sums[query[A-1:0]] : final_l,
        phase[0] || phase[9],phase[6] || phase[15],phase[7] || phase[16],
        final_m,final_l,scale,replace);
    // At t+15 the first scale is still present. At t+18 it has been
    // replaced by the second. RAM reads precede both by one edge.
    assign get0=phase[13] || rd!=0;
    assign key0=phase[13] ? k : k_read;
    assign beat0=rd;
    assign get1=(phase[16] || col!=0) && (phase[16] ? !masked : (!diagonal || q_value!=k_value));
    assign key1=(phase[16] ? k : k_value)+1'b1;
    assign beat1=col;
    assign restore=get0 && (!first || key0!=0);
    assign commit=phase[20] || wr!=0;
    assign wq=phase[20] ? q : q_write;
    assign wk=(phase[20] ? k : k_write)+1'b1;
    assign wb=wr;
    wire [15:0] rq=phase[13] ? q : q_read;
    wire [127:0] link;
    wave_carry #(.N(N),.W(4)) carry(clk,reset,restore || extract,extract ? pos : rq,
        extract ? next_word : rd,commit,wq,wb,result,incoming);
    lean_vector left(clk,reset,phase[14],scale,replace,first && k==0,1'b0,incoming,v0,link);
    lean_vector right(clk,reset,phase[17],scale,replace,1'b0,masked,link,v1,result);
    assign emit_m=maxima[pos[A-1:0]];
    assign emit_l=sums[pos[A-1:0]];
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset) begin
        if(valid[1]!==phase[0]) $fatal(1,"second score misaligned");
        if(valid[0] && |phase) $fatal(1,"overlapping scalar windows");
        if(commit && ^result===1'bx) $fatal(1,"undefined vector write");
        if(phase[13] && rd!=0 || phase[16] && col!=0 || phase[20] && wr!=0)
            $fatal(1,"overlapping vector window");
    end
`endif
endmodule
