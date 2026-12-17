`timescale 1ns/1ps
// Two independent W4 cached PEs sharing a K/V broadcast, each with four
// resident query states. One command applies all pages to eight queries.
// Page 0 arrives first, followed by the query rows, then remaining KV
// pages. Only the last page is causal. Each output carries (m,l,U).
module expanded_cache (
    input wire clk,reset,start_valid, output wire start_ready,
    input wire [15:0] pages,
    input wire kv_valid, output wire kv_ready, input wire [63:0] k_in,v_in,
    input wire q_valid, output wire q_ready, input wire [63:0] q_in,
    output wire out_valid, input wire out_ready, output wire out_meta,out_last,
    output wire [15:0] out_index, output wire [31:0] out_m,out_l,
    output wire [127:0] out_u, output wire done
);
    reg live,initial_fill,first_page;
    reg [15:0] pages_to_fill,pages_left;
    reg [7:0] resident;
    reg [2:0] fill_row,key;
    reg [4:0] kv_word,q_word;
    reg [3:0] filled_q;
    reg [1:0] pair_index;
    reg primed,busy;
    reg [2:0] complete_pairs,emit_row;
    reg header;
    reg [4:0] emit_word;

    assign start_ready=!reset && !live && (!start_valid || pages!=0);
    wire begin_cmd=start_ready && start_valid;
    assign q_ready=!reset && live && !initial_fill && filled_q!=8;
    // A key's slot is released only after the fourth pair has consumed
    // it. A later page can then be loaded into that bank while another
    // bank broadcasts. A delayed refill stalls at the next missing key.
    assign kv_ready=!reset && live && !q_ready && pages_to_fill!=0 && !resident[fill_row];
    wire kv_write=kv_ready && kv_valid;
    wire q_write=q_ready && q_valid;
    wire final_page=pages_left==1;
    wire first_key=first_page && key==0;
    wire last_key=key==(final_page ? {pair_index,1'b1} : 3'd7);
    wire [1:0] active={1'b1,!(final_page && last_key)};
    wire [1:0] ready,qk,uv,valid_u,done_pe;
    wire launch=primed && ready[1] && (!active[0] || ready[0]);
    wire advance=busy && done_pe[1];
    wire end_pair=advance && last_key;
    wire end_page=end_pair && pair_index==3;
    wire [1:0] next_pair=end_pair ? pair_index+1'b1 : pair_index;
    wire [2:0] next_key=advance ? (last_key ? 3'd0 : key+1'b1) : key;
    wire [3:0] required_q={1'b0,next_pair,1'b0}+4'd2;
    wire prime=live && complete_pairs!=4 && !(end_page && final_page)
               && ((!busy && !primed) || advance) && resident[next_key] && filled_q>=required_q;

    // Emit completed pairs in order. Another pair may still be computing.
    assign out_valid=!reset && live && filled_q==8 && pages_to_fill==0
                     && {1'b0,emit_row[2:1]}<complete_pairs;
    assign out_meta=out_valid && header;
    assign out_last=out_valid && !header && (&emit_word);
    assign out_index={13'd0,emit_row};
    assign done=out_ready && out_last && emit_row==7;
    wire extract=out_valid && (header ? out_ready : !(out_last && out_ready));
    wire [4:0] extract_word=header ? 5'd0 : emit_word+out_ready;

    always @(posedge clk) begin
        if(reset || begin_cmd) begin
            live<=!reset; initial_fill<=1; first_page<=1;
            pages_to_fill<=pages; pages_left<=pages;
            resident<=0; fill_row<=0; kv_word<=0; filled_q<=0; q_word<=0;
            key<=0; pair_index<=0; primed<=0; busy<=0;
            complete_pairs<=0; emit_row<=0; header<=1; emit_word<=0;
        end else begin
            if(kv_write) begin
                kv_word<=kv_word+1'b1;
                if(&kv_word) begin
                    resident[fill_row]<=1;
                    fill_row<=fill_row+1'b1;
                    if(&fill_row) begin
                        initial_fill<=0;
                        pages_to_fill<=pages_to_fill-1'b1;
                    end
                end
            end
            if(q_write) begin
                q_word<=q_word+1'b1;
                if(&q_word) filled_q<=filled_q+1'b1;
            end
            if(prime) primed<=1;
            if(launch) begin busy<=1; primed<=0; end
            if(advance) begin
                busy<=0;
                key<=next_key;
                pair_index<=next_pair;
                if(pair_index==3) resident[key]<=0;
                if(end_pair && final_page) complete_pairs<=complete_pairs+1'b1;
                if(end_page) begin
                    pages_left<=pages_left-1'b1;
                    first_page<=0;
                end
            end
            if(out_valid && out_ready) begin
                if(header) header<=0;
                else begin
                    emit_word<=emit_word+1'b1;
                    if(out_last) begin
                        emit_row<=emit_row+1'b1;
                        header<=1;
                        if(done) live<=0;
                    end
                end
            end
        end
    end

    // PE 1 always runs. A masked PE 0 remains idle on the single final
    // update of each diagonal pair. The common beat counters track PE 1.
    reg [4:0] rq,ru,wu;
    reg step_v,prime_u,return_u;
    wire step_k=launch || (qk[1] && !(&rq));
    wire first_v=qk[1] && (&rq);
    wire read_v=first_v || (uv[1] && !(&ru));
    wire read_k=prime || launch || (qk[1] && rq<30);
    wire [4:0] ka=prime ? 5'd0 : (launch ? 5'd1 : rq+5'd2);
    wire [4:0] va=first_v ? 5'd0 : ru+1'b1;
    wire [2:0] fetch_key=prime ? next_key : key;
    wire [63:0] ks[0:7],vs[0:7];
    reg [63:0] k,v;
    always @(posedge clk) begin
        if(reset || begin_cmd) begin
            rq<=0; ru<=0; wu<=0;
            step_v<=0; prime_u<=0; return_u<=0;
        end else begin
            if(qk[1]) rq<=rq+1'b1;
            if(uv[1]) ru<=ru+1'b1;
            if(valid_u[1]) wu<=wu+1'b1;
            if(step_k) k<=ks[key];
            step_v<=read_v;
            if(step_v) v<=vs[key];
            prime_u<=first_v;
            return_u<=!first_key && (prime_u || (uv[1] && !(&ru)));
        end
    end
    wire [31:0] maxima[0:7],sums[0:7];
    wire [127:0] us[0:7];
    assign out_m=maxima[emit_row];
    assign out_l=sums[emit_row];
    assign out_u=(out_valid && !header) ? us[emit_row] : 0;

    genvar b,c,s,t;
    generate
        for(b=0;b<8;b=b+1) begin : cache
            wire write=kv_write && fill_row==b;
            wire readk=read_k && fetch_key==b;
            wire readv=read_v && key==b;
            fakeram45_32x64 k_bank(
                .clk(clk),.ce_in(!reset && (readk || write)),.we_in(write),
                .addr_in(write ? kv_word : ka),.wd_in(k_in),.w_mask_in(~64'd0),.rd_out(ks[b]));
            fakeram45_32x64 v_bank(
                .clk(clk),.ce_in(!reset && (readv || write)),.we_in(write),
                .addr_in(write ? kv_word : va),.wd_in(v_in),.w_mask_in(~64'd0),.rd_out(vs[b]));
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset) begin
                if(write && (readk || readv)) $fatal(1,"expanded KV collision");
                if((readk || readv) && !resident[b]) $fatal(1,"unfilled expanded KV slot");
            end
`endif
        end
        for(c=0;c<2;c=c+1) begin : lane
            wire [63:0] qs[0:3];
            wire [127:0] partial[0:3];
            wire [31:0] previous_m[0:3],previous_l[0:3];
            wire [31:0] next_m,next_l;
            wire [127:0] next_u;
            reg [127:0] prior;
            always @(posedge clk) if(return_u && active[c]) prior<=partial[pair_index];
            attention_pe #(.LANES(4),.DOT_LANES(4),.OVERLAP(1),.PIPE_EXP(1)) pe(
                .clk(clk),.reset(reset),.start_valid(launch && active[c]),.start_ready(ready[c]),
                .first(first_key),.m_in(previous_m[pair_index]),.l_in(previous_l[pair_index]),
                .qk_valid(1'b1),.qk_ready(qk[c]),.q(qs[pair_index]),.k(k),
                .uv_valid(1'b1),.uv_ready(uv[c]),.u_in(prior),.v(v),
                .u_valid(valid_u[c]),.u_ready(1'b1),.u_out(next_u),
                .done_valid(done_pe[c]),.done_ready(1'b1),.m_out(next_m),.l_out(next_l),.score());
            for(s=0;s<4;s=s+1) begin : slot
                localparam I=2*s+c;
                reg [31:0] m,l;
                wire qw=q_write && filled_q==I;
                wire qr=pair_index==s && active[c] && step_k;
                wire ur=pair_index==s && active[c] && !first_key && (prime_u || (uv[c] && !(&ru)));
                wire uw=pair_index==s && valid_u[c];
                wire ex=extract && emit_row==I;
                wire [4:0] ua=ex ? extract_word : (uw ? wu : (prime_u ? 5'd0 : ru+1'b1));
                always @(posedge clk) if(done_pe[c] && pair_index==s) begin
                    m<=next_m;
                    l<=next_l;
                end
                assign previous_m[s]=m;
                assign previous_l[s]=l;
                assign maxima[I]=m;
                assign sums[I]=l;
                assign us[I]=partial[s];
                fakeram45_32x64 q_bank(
                    .clk(clk),.ce_in(!reset && (qr || qw)),.we_in(qw),
                    .addr_in(qw ? q_word : (launch ? 5'd0 : rq+1'b1)),.wd_in(q_in),
                    .w_mask_in(~64'd0),.rd_out(qs[s]));
                for(t=0;t<2;t=t+1) begin : half
                    fakeram45_32x64 u_bank(
                        .clk(clk),.ce_in(!reset && (ur || uw || ex)),.we_in(uw),
                        .addr_in(ua),.wd_in(next_u[t*64+:64]),.w_mask_in(~64'd0),
                        .rd_out(partial[s][t*64+:64]));
                end
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset) begin
                    if(qw && qr) $fatal(1,"expanded Q collision");
                    if((0+ur+uw+ex)>1) $fatal(1,"expanded U collision");
                end
`endif
            end
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset) begin
                if(qk[c] && ^{k,qs[pair_index]}===1'bx) $fatal(1,"unavailable K or Q");
                if(uv[c] && ^v===1'bx) $fatal(1,"unavailable V");
                if(uv[c] && !first_key && (return_u || ^prior===1'bx)) $fatal(1,"unavailable U");
                if(busy && done_pe[c]!=(active[c] && done_pe[1])) $fatal(1,"PE skew");
            end
`endif
        end
    endgenerate
endmodule
