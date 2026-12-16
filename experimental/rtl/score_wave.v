// Two head rows, two physical KV columns, d=128. Scalar MAC plane and
// vector plane are independent. One complete lower wave per 128 clocks.
// V is two single-port macros. K, Q and feedback use register arrays.
module score_wave #(parameter EARLY=1, STREAM=1) (
    input wire clk,reset,start_valid, output wire start_ready,
    input wire kv_valid, output wire kv_ready, input wire [31:0] k_in,v_in,
    input wire q_valid, output wire q_ready, input wire [31:0] q_in,
    output wire out_valid, input wire out_ready, output wire [2:0] out_index,
    output wire [4:0] out_beat, output wire [63:0] out_m,out_l,
    output wire [255:0] out_u, output wire done
);
    localparam IDLE=0,LOAD=1,ISSUE=2,DRAIN=3,EMIT=4,REFEED=5;
    reg [2:0] phase,base,query;
    reg [6:0] elem;
    reg [7:0] output_pos;
    reg [31:0] key [0:127];
    wire [63:0] north_v0,north_v1;
    reg [63:0] south_v0,south_v1;
    wire [3:0] valid;
    wire v_forward,v_take0,v_take1;
    wire [4:0] v_beat0,v_beat1;
    wire install=kv_valid && kv_ready;
    // One read per value beat, irrespective of the number of head rows.
    // Each VPU sees the same sequence as the VPU immediately above it.
    wave_v_column col0(clk,reset,install,elem,v_in[15:0],
        valid[0],v_take0,v_beat0,north_v0);
    wave_v_column col1(clk,reset,install,elem,v_in[31:16],
        v_forward,v_take1,v_beat1,north_v1);
    always @(posedge clk) begin
        if(v_take0) south_v0<=north_v0;
        if(v_take1) south_v1<=north_v1;
    end
    reg [31:0] queries [0:1023];
    wire [9:0] qa={query,elem};
    wire [31:0] lower_q=base==0 ? q_in : queries[qa];
    wire [127:0] score;
    wire [63:0] qi,ki;
    wire [1:0] pass_last;
    assign start_ready=!reset && phase==IDLE;
    assign kv_ready=!reset && (phase==LOAD || phase==REFEED);
    assign q_ready=!reset && phase==ISSUE && base==0;
    wire issue=!reset && ((phase==ISSUE && (base!=0 || q_valid)) ||
                           (phase==REFEED && kv_valid));
    wire [1:0] safe_reuse;
    assign out_valid=!reset && phase==EMIT;
    assign out_index=output_pos[7:5];
    assign out_beat=output_pos[4:0];
    assign done=out_valid && out_ready && (&output_pos);

    systolic_scores #(.H(2),.C(2)) bottom(
        .clk(clk),.reset(reset),.in_valid(issue),.q_index({13'b0,query}),
        .key_base({13'b0,base}),.q_in(lower_q),.k_in(phase==REFEED ? k_in : key[elem]),
        .score_valid(valid),.score(score),.score_q(qi),.score_k(ki));

    always @(posedge clk) begin
        if(reset) begin phase<=IDLE; elem<=0; query<=0; base<=0; output_pos<=0; end
        else case(phase)
            IDLE: if(start_valid) begin phase<=LOAD; elem<=0; query<=0; base<=0; end
            LOAD: if(kv_valid) begin
                key[elem]<=k_in; elem<=elem+1'b1;
                if(&elem) begin phase<=ISSUE; query<=base; end
            end
            ISSUE: if(issue) begin
                if(base==0) queries[qa]<=q_in;
                elem<=elem+1'b1;
                if(&elem) begin
                    if(query==7) phase<=DRAIN;
                    else query<=query+1'b1;
                end
            end
            // Head 1, column 1 is the last V consumer. Once it has taken
            // words 0..3, its 4 words per 2 clocks outrun our 1 per clock.
            // Forward each incoming K word to the MAC and store it for
            // the remaining queries. The previous score tags stay live.
            DRAIN: if(STREAM && base!=6 && safe_reuse[1]) begin
                base<=base+2; query<=base+2; phase<=REFEED;
            end else if(pass_last[1]) begin
                if(base==6) begin phase<=EMIT; output_pos<=0; end
                else begin base<=base+2; phase<=LOAD; end
            end
            REFEED: if(issue) begin
                key[elem]<=k_in; elem<=elem+1'b1;
                if(&elem) begin query<=query+1'b1; phase<=ISSUE; end
            end
            EMIT: if(out_ready) begin
                output_pos<=output_pos+1'b1;
                if(&output_pos) phase<=IDLE;
            end
        endcase
    end

    genvar h;
    generate for(h=0;h<2;h=h+1) begin : head
        localparam J=2*h;
        // The score from column one arrives a cycle later. Hold it until
        // the previous VPU produces the matching (m,l,u) state.
        reg [31:0] saved_score;
        reg [2:0] tag0,tag1,waiting_q,live_base;
        reg pending;
        wire [2:0] new_q=qi[16*J+:3];
        wire [31:0] maxima0,denom0,maxima1,denom1;
        wire [127:0] result0,result1;
        wire sr0,sr1,read0,read1,write0,write1,done0,done1;
        reg [4:0] r0,r1,w0,w1;
        reg [31:0] m [0:7],l [0:7];
        reg [127:0] carry [0:255];
        // In early mode the two vector streams are separated by four
        // beats. A short circular register file supports one read and
        // one write per clock. The late control buffers two whole rows.
        reg [127:0] between [0:(EARLY ? 7 : 63)];
        wire [5:0] rd_slot=EARLY ? {3'b0,r1[2:0]} : {tag1[0],r1};
        wire [5:0] wr_slot=EARLY ? {3'b0,w0[2:0]} : {tag0[0],w0};
        wire [63:0] v0=h==0 ? north_v0 : south_v0;
        wire [63:0] v1=h==0 ? north_v1 : south_v1;
        wire masked=tag0==live_base;
        assign safe_reuse[h]=read1 && r1==0 && tag1==7;
        // The maximum and denominator are valid at the first UV handshake.
        // VPU1 can prepare its scale factors while VPU0 generates vector beats.
        wire forward=(EARLY ? (read0 && r0==0) : done0) && !masked;
        if(h==0) begin : north
            assign v_forward=forward;
            assign v_take0=read0;
            assign v_take1=read1;
            assign v_beat0=r0;
            assign v_beat1=r1;
        end
        wire [127:0] incoming=live_base==0 ? 0 : carry[{tag0,r0}];
        score_vpu #(.LANES(4)) vpu0(
            .clk(clk),.reset(reset),.start_valid(valid[J]),.start_ready(sr0),
            .first(base==0),.score(score[32*J+:32]),.m_in(m[new_q]),.l_in(l[new_q]),
            .uv_valid(1'b1),.uv_ready(read0),.u_in(incoming),.v(v0),
            .u_valid(write0),.u_ready(1'b1),.u_out(result0),
            .done_valid(done0),.done_ready(1'b1),.m_out(maxima0),.l_out(denom0));
        score_vpu #(.LANES(4)) vpu1(
            .clk(clk),.reset(reset),.start_valid(forward),.start_ready(sr1),
            .first(1'b0),.score(saved_score),.m_in(maxima0),.l_in(denom0),
            .uv_valid(1'b1),.uv_ready(read1),.u_in(between[rd_slot]),.v(v1),
            .u_valid(write1),.u_ready(1'b1),.u_out(result1),
            .done_valid(done1),.done_ready(1'b1),.m_out(maxima1),.l_out(denom1));

        assign pass_last[h]=done1 && tag1==7;
        assign out_m[32*h+:32]=m[out_index];
        assign out_l[32*h+:32]=l[out_index];
        assign out_u[128*h+:128]=carry[output_pos];
        always @(posedge clk) begin
            if(reset) begin
                r0<=0; r1<=0; w0<=0; w1<=0; tag0<=0; tag1<=0; pending<=0;
            end else begin
                if(valid[J]) begin tag0<=new_q; live_base<=ki[16*J+:3]; end
                if(valid[J+1]) begin
                    pending<=1; saved_score<=score[32*(J+1)+:32];
                    waiting_q<=qi[16*(J+1)+:3];
                end
                if(read0) r0<=r0+1'b1;
                if(read1) r1<=r1+1'b1;
                if(write0) begin
                    if(masked) carry[{tag0,w0}]<=result0;
                    else between[wr_slot]<=result0;
                    w0<=w0+1'b1;
                end
                if(write1) begin carry[{tag1,w1}]<=result1; w1<=w1+1'b1; end
                if(forward) tag1<=tag0;
                if(done0) begin
                    pending<=0;
                    if(masked) begin m[tag0]<=maxima0; l[tag0]<=denom0; end
                end
                if(done1) begin m[tag1]<=maxima1; l[tag1]<=denom1; end
            end
        end
`ifdef SRAM_CHECK
        integer stored;
        always @(posedge clk) begin
            if(reset) stored<=0;
            else if(EARLY) begin
                if(read1 && stored==0) $fatal(1,"empty vector FIFO");
                if(write0 && !masked && stored>=8) $fatal(1,"full vector FIFO");
                stored<=stored+(write0 && !masked)-read1;
                if(done1 && stored!=0) $fatal(1,"stranded vector beats");
            end
        end
        always @(posedge clk) if(!reset) begin
            if(valid[J] && (!sr0 || ki[J*16+:16]!=base)) $fatal(1,"VPU0 alignment");
            if(valid[J+1] && (pending || ki[16*(J+1)+:16]!=base+1)) $fatal(1,"score FIFO full or key mismatch");
            if(done0 && (!pending || waiting_q!==tag0 || r0!=0 || w0!=0)) $fatal(1,"score/state misalignment");
            if(forward && !sr1) $fatal(1,"VPU1 busy");
            if(done1 && (r1!=0 || w1!=0)) $fatal(1,"short VPU1 state");
            if(forward && (!pending || waiting_q!==tag0)) $fatal(1,"early score mismatch");
            if(write0 && read1 && wr_slot==rd_slot && !masked) $fatal(1,"state FIFO conflict");
            if(write0 && write1 && masked) $fatal(1,"carry collision");
            // On the same query VPU1 may overwrite consumed beats of the
            // previous pass while VPU0 reads farther ahead in that row.
            if(write1 && read0 && tag1==tag0 && w1>=r0) $fatal(1,"carry overwrite before read");
            if(valid[J] && (r0!=0 || w0!=0)) $fatal(1,"start timing");
        end
`endif
    end endgenerate
`ifdef SRAM_CHECK
    reg [1:0] transit;
    always @(posedge clk) begin
        if(reset) transit<=0;
        else begin
            if({head[1].read1,head[1].read0}!==transit) $fatal(1,"V relay desynchronized");
            transit<={head[0].read1,head[0].read0};
        end
    end
`endif
endmodule

// Pack four consecutive half values into one SRAM row. The old pass
// prefetches every second clock. A pending write waits for a free cycle.
module wave_v_column(
    input wire clk,reset,install,input wire [6:0] elem,input wire [15:0] v_in,
    input wire start,take,input wire [4:0] beat,output wire [63:0] value
);
    reg [47:0] pack_v;
    reg [63:0] queued,keep;
    reg [4:0] dest;
    reg pending,fresh;
    wire fetch=start || (take && !(&beat));
    wire commit=pending && !fetch;
    wire [4:0] addr=commit ? dest : start ? 0 : beat+1'b1;
    wire [63:0] data;
    assign value=fresh ? data : keep;
    fakeram45_32x64 mem(.clk(clk),.ce_in(!reset && (fetch || commit)),.we_in(commit),
        .addr_in(addr),.wd_in(queued),.w_mask_in(~64'd0),.rd_out(data));
    always @(posedge clk) begin
        if(reset) begin fresh<=0; pending<=0; end
        else begin
            if(fresh) keep<=data;
            fresh<=fetch;
            if(commit) pending<=0;
            if(install) begin
                pack_v<={v_in,pack_v[47:16]};
                if(&elem[1:0]) begin
                    queued<={v_in,pack_v}; dest<=elem[6:2]; pending<=1;
                end
            end
        end
    end
`ifdef SRAM_CHECK
    reg [31:0] unread;
    always @(posedge clk) begin
        if(reset) unread<=0;
        else begin
            if(install && (&elem[1:0]) && pending && !commit) $fatal(1,"V queue overflow");
            if(start) begin
                if(pending || (|unread)) $fatal(1,"incomplete V transaction");
                unread<=32'hfffffffe;
            end else if(fetch) unread[addr]<=0;
            if(commit && unread[dest]) $fatal(1,"overwrote unread V");
            if(take && ^value===1'bx) $fatal(1,"invalid V data");
        end
    end
`endif
endmodule
