// One command computes eight consecutive queries at the end of a sequence
// of complete 8-row KV pages. Refill the same 16 K/V banks on each page.
// Each query and its (m,l,u) stay resident until the final diagonal page.
// Reuse each K/V pair immediately after its final Q7 commit. The next
// page starts issuing as soon as the first pair is installed, while the
// previous page's final scores and U vectors can still be in flight.
module paged_overlap(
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
    reg first,header,upper_diagonal;
    reg [15:0] to_load;
    reg [7:0] refill;
    reg [3:0] released,resident;
    wire [7:0] qread,kread;
    wire [2:0] dest={refill[4:3],refill[5]};
    wire [1:0] fill_pair=refill[7:6];
    wire [15:0] wq,wk;
    wire [4:0] wb;
    wire commit;
    wire release_pair=commit && wq==7 && wb==31;
    wire [1:0] valid;
    wire [31:0] qi,ki;
    wire diagonal=remaining==1;
    wire slot=phase==ISSUE && gap==0;
    wire launch=slot && pos<filled && resident[base[2:1]];
    wire put_kv=kv_valid && kv_ready;
    wire put_q=q_valid && q_ready;
    wire complete;
    assign start_ready=!reset && phase==IDLE && (!start_valid || pages!=0);
    // The final old query releases V and the corresponding K segments.
    // K strips for later pairs can still be reading the same banks.
    // Only grant a refill on a free bank. A delayed source stalls the
    // dependent launch on a 32-cycle slot, preserving carry beat parity.
    assign kv_ready=!reset && (phase==KV || (phase==ISSUE && filled==8 &&
                    to_load!=0 && released[fill_pair] && !kread[dest]));
    assign q_ready=!reset && (phase==QUERY || (phase==ISSUE && filled<8));
    assign out_valid=!reset && phase==EMIT;
    assign out_meta=out_valid && header;
    assign out_last=out_valid && !header && (&word_index);
    assign out_index={13'd0,pos};
    assign done=out_last && out_ready && pos==7;

    always @(posedge clk) begin
        if(reset || (start_valid && start_ready)) begin
            to_load<=pages; refill<=0; released<=15; resident<=0; upper_diagonal<=0;
        end else begin
            if(put_kv) begin
                refill<=refill+1'b1;
                if(&refill) to_load<=to_load-1'b1;
                if(&refill[5:0]) begin resident[fill_pair]<=1; released[fill_pair]<=0; end
            end
            if(launch && pos==7) resident[base[2:1]]<=0;
            if(release_pair) released[wk[2:1]]<=1;
            // A score and the preceding page's V read tail can overlap.
            // Q7 is always unmasked. By the time Q0's score arrives the
            // preceding Q6 score is at least 64 clocks old, past all V reads.
            if(valid[0] && qi[15:0]==0 && ki[15:0]==0) upper_diagonal<=diagonal;
        end
    end
    always @(posedge clk) begin
        if(reset) begin
            phase<=IDLE; base<=0; pos<=0; filled<=0; word_index<=0;
            gap<=0; cursor<=0; header<=0; first<=1; remaining<=0;
        end else case(phase)
            IDLE: if(start_valid && start_ready) begin
                phase<=KV; pos<=0; filled<=0; base<=0; word_index<=0;
                cursor<=0; gap<=0; header<=0; first<=1; remaining<=pages;
            end
            KV: if(put_kv && (&refill)) phase<=QUERY;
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
                    else if(base==6) begin
                        if(diagonal) phase<=DRAIN;
                        else begin
                            pos<=0; base<=0; gap<=31; first<=0; remaining<=remaining-1'b1;
                        end
                    end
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
                phase<=EMIT; header<=1;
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
            qa=word_index; ka={fill_pair,refill[2:0]}; qr=0; kr=0;
            for(a=0;a<4;a=a+1) begin
                if(fetch[a] && qid[a]==j) begin qa=offset[a][6:2]; qr=1; end
                if(fetch[a] && offset[a][6:5]==j/2) begin
                    ka={bid[a][2:1],offset[a][4:2]}; kr=1;
                end
            end
        end
        assign qread[j]=qr;
        assign kread[j]=kr;
        wire wk=put_kv && dest==j;
        wire wq=put_q && filled==j;
        fakeram45_32x64 keys(clk,!reset && (kr || wk),wk,ka,k_in,64'hffffffffffffffff,krow[j]);
        fakeram45_32x64 queries(clk,!reset && (qr || wq),wq,qa,q_in,64'hffffffffffffffff,qrow[j]);
`ifdef SRAM_CHECK
        always @(posedge clk) if(!reset && ((kr && wk) || (qr && wq))) $fatal(1,"bank collision");
`endif
    end endgenerate

    wire [63:0] score;
    interleaved_scores #(.H(1),.C(2),.L(4)) bottom(clk,reset,stream_valid,tq,tk,qstream,kstream,
        valid,score,qi,ki);
    wire [63:0] v0,v1;
    wire get0,get1;
    wire [4:0] beat0,beat1;
    wire [15:0] key0,key1;
    // The even and odd V readers have independent token banks. Only a
    // released token may be written concurrently with reads of other banks.
    wire [63:0] values[0:7];
    reg [1:0] select0,select1;
    always @(posedge clk) begin
        if(get0) select0<=key0[2:1];
        if(get1) select1<=key1[2:1];
    end
    assign v0=values[{select0,1'b0}];
    assign v1=values[{select1,1'b1}];
    generate for(j=0;j<8;j=j+1) begin : vs
        wire we=put_kv && refill[7:5]==j;
        wire re=(j%2) ? get1 && key1==j : get0 && key0==j;
        wire [4:0] addr=we ? refill[4:0] : ((j%2) ? beat1 : beat0);
        fakeram45_32x64 mem(clk,!reset && (re || we),we,addr,v_in,64'hffffffffffffffff,values[j]);
`ifdef SRAM_CHECK
        always @(posedge clk) if(!reset && re && we) $fatal(1,"V collision");
`endif
    end endgenerate
    wire extract=out_valid && out_ready && (header || !out_last);
    wire [4:0] next_word=header ? 0 : word_index+1'b1;
    reg fresh;
    reg [127:0] held;
    wire [15:0] mq,mk;
    wire expected_meta,restore;
    wire [31:0] final_m,final_l;
    wire [127:0] result,incoming;
    assign complete=commit && wq==7 && wk==7 && wb==31;
    paged_upper vpu(clk,reset,first,upper_diagonal,valid,score,qi[15:0],ki[15:0],
        v0,v1,extract,out_index,next_word,get0,get1,key0,key1,beat0,beat1,
        restore,commit,expected_meta,mq,mk,wq,wk,wb,final_m,final_l,result,out_m,out_l,incoming);
    always @(posedge clk) begin
        fresh<=!reset && extract;
        if(fresh) held<=incoming;
    end
    assign out_u=header ? 0 : (fresh ? incoming : held);
endmodule
