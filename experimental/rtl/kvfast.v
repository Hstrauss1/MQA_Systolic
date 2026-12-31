// Scaled physical test vehicle: 2 shared-KV heads x 2 fixed columns,
// two passes, d=128, four serial dot lanes. The external normalizer takes
// FP32 (m,l,U) as in kvphy. FAST selects the II=32 upper PE. OVERLAP
// schedules the second K and V fills independently after their last reads.
// Each input bus has 128 bits. The north pair is read once per pass.
// Neither K nor V is changed within a stage's live pass.
`timescale 1ns/1ps

module kvfast_pe #(parameter FAST=1, DELAY=0) (
    input wire clk,reset,load_k,load_v,
    input wire [4:0] addr,
    input wire [63:0] key,value,
    input wire [3:0] q_en,
    input wire [6:0] phase,
    input wire [63:0] q_in,
    output reg [3:0] q_en_r,
    output reg [6:0] phase_r,
    output reg [63:0] q_r,
    input wire [1:0] query,
    input wire read_v,
    input wire [4:0] addr_v,
    input wire launch,first,identity,
    input wire [31:0] m,l,
    input wire stream,
    input wire [127:0] u,
    output wire meta,valid,
    output wire [31:0] m_out,l_out,out_m,out_l,
    output wire [127:0] u_out
);
    wire [63:0] k,v;
    fakeram45_32x64 ks(.clk(clk),.ce_in(load_k || (|q_en)),.we_in(load_k),
        .addr_in(load_k ? addr : phase[4:0]),.wd_in(key),
        .w_mask_in(~64'd0),.rd_out(k));
    fakeram45_32x64 vs(.clk(clk),.ce_in(load_v || read_v),.we_in(load_v),
        .addr_in(load_v ? addr : addr_v),.wd_in(value),
        .w_mask_in(~64'd0),.rd_out(v));
    always @(posedge clk) begin
        q_en_r<=reset ? 0 : q_en;
        phase_r<=phase;
        q_r<=q_in;
    end
    wire [3:0] complete;
    wire [127:0] scores;
    wire [31:0] score=scores[32*query+:32];
    genvar j;
    generate for(j=0;j<4;j=j+1) begin: serial
        wire [1:0] section=phase_r[6:5]-j;
        wire [6:0] elem={section,phase_r[4:0]};
        // Keep completed scores alive during K refill. A lane is cleared
        // on its next first SRAM request, one edge before its first MAC.
        wire clear=q_en[j] && phase==32*j;
        kvphy_mac mac(clk,reset,clear,q_en_r[j],elem==0,elem==127,
                      q_r[16*j+:16],k[16*section+:16],complete[j],scores[32*j+:32]);
    end endgenerate

    wire ready,accept;
    generate if(FAST) begin: fast
        kvfast_vpu #(.DELAY(DELAY)) upper(
            .clk(clk),.reset(reset),.start_valid(launch),.first(first),
            .identity(identity),.score(score),.m_in(m),.l_in(l),.u_in(u),.v(v),
            .start_ready(ready),.meta_valid(meta),.m_out(m_out),.l_out(l_out),
            .uv_ready(accept),.u_valid(valid),.u_out(u_out),.out_m(out_m),.out_l(out_l));
    end else begin: original
        wire done_vpu;
        score_vpu #(.LANES(4)) upper(
            .clk(clk),.reset(reset),.start_valid(launch),.start_ready(ready),
            .first(first),.score(score),.m_in(m),.l_in(l),
            .uv_valid(stream),.uv_ready(accept),.u_in(u),.v(v),
            .u_valid(valid),.u_ready(1'b1),.u_out(u_out),
            .done_valid(done_vpu),.done_ready(1'b1),.m_out(m_out),.l_out(l_out));
        assign out_m=m_out;
        assign out_l=l_out;
        assign meta=accept;
    end endgenerate
`ifndef SYNTHESIS
    always @(posedge clk) if(!reset) begin
        if(load_k && (|q_en)) $fatal(1,"K port collision");
        if(load_v && read_v) $fatal(1,"V port collision");
        if(launch && (!ready || !complete[query])) $fatal(1,"Live score hazard");
        if(stream && !accept) $fatal(1,"Missed VPU stream");
        if(FAST && stream!==accept) $fatal(1,"Vector beat misaligned");
    end
`endif
endmodule

// Synchronous, no stalls. Output pass_idx identifies the retiring upper
// pass. With OVERLAP=1 simultaneous load and load_v request pass 0, and a
// single strobe requests the corresponding pass 1 word. Otherwise both
// strobes are asserted together and pass_idx selects the pass. The west
// stream's four fixed query lanes refer to the same Q in both passes.
module kvfast #(parameter FAST=1, OVERLAP=1) (
    input wire clk,reset,start,causal,decode,
    input wire [127:0] q_in,k_in,v_in,
    output wire ready,done,load,pass_idx,
    output wire [4:0] kv_addr,
    output wire [3:0] q_en,
    output wire [27:0] q_idx,
    output wire out_valid,
    output wire [1:0] out_tag,
    output wire [4:0] out_idx,
    output wire [255:0] u_out,
    output wire [63:0] m_out,l_out,
    output wire load_v
);
    reg running,finished,mask,one;
    reg [10:0] tick,next_launch;
    reg [1:0] query;
    assign ready=!running && !finished;
    assign done=finished;

    // Fixed-latency schedule for this size only. The first Q starts at
    // 33 (32 north writes + south hop). Its right dot finishes 131 edges
    // later. For pass 0 the final query always visits both columns.
    wire [10:0] last_launch=one ? 164 : FAST ? 260 : mask ? 432 : 446;
    wire [10:0] end0=last_launch+(FAST ? 53 : 93);
    assign pass_idx=tick>=end0;
    wire [1:0] first1=one ? 3 : mask ? 2 : 0;
    // Last K read = 33 + (one ? 0 : 96) + 127 + right hop.
    // Last V read leads the last saved beat by four edges.
    wire [10:0] k_start=OVERLAP ? (one ? 162 : 258) : end0;
    wire [10:0] v_start=OVERLAP ? end0-4 : end0;
    // Original upper PE only: keep old scores until their launches and
    // place the first restored V read exactly after the south fill.
    wire [10:0] q_start=OVERLAP && !FAST && !one ?
        v_start+33-131-(mask ? 12 : 23) : k_start+33;
    wire kv_pass=tick>=32;
    wire [10:0] k_age=tick-k_start;
    wire [10:0] v_age=tick-v_start;
    assign load=running && (!kv_pass || k_age<32);
    assign load_v=running && (!kv_pass || v_age<32);
    assign kv_addr=!kv_pass ? tick[4:0] : load ? k_age[4:0] : v_age[4:0];
    wire q_pass=tick>=q_start;
    wire [1:0] initial_query=q_pass ? first1 : one ? 3 : 0;
    wire [10:0] age=tick-(q_pass ? q_start : 11'd33)+{initial_query,5'b0};
    genvar j,h;
    generate for(j=0;j<4;j=j+1) begin: west
        assign q_en[j]=running && j>=initial_query && age>=32*j && age<32*j+128;
        assign q_idx[7*j+:7]=age-32*j;
    end endgenerate

    reg south_k,south_v;
    reg [4:0] addr_down;
    reg [127:0] k_down,v_down;
    always @(posedge clk) begin
        south_k<=!reset && load;
        south_v<=!reset && load_v;
        if(load || load_v) addr_down<=kv_addr;
        if(load) k_down<=k_in;
        if(load_v) v_down<=v_in;
    end

    // Three independent tags keep the scalar, vector read and retirement
    // boundaries aligned when successive queries overlap within a PE.
    wire launch0=running && tick==next_launch;
    wire bypass=mask && query=={pass_idx,1'b0};
    reg [22:0] wave;
    reg [1:0] front_query,read_query,restore_query,retire_query;
    reg front_mask,read_mask,retire_mask;
    wire [1:0] score_query=launch0 ? query : front_query;
    wire launch1=FAST ? wave[8] : wave[10] && !front_mask;
    wire begin_read=FAST ? wave[13] : front_mask ? wave[11] : wave[22];
    wire read_tag=FAST ? wave[12] : front_mask ? wave[10] : wave[21];
    wire retire_tag=FAST ? wave[19] : wave[10];
    reg [4:0] rbeat,wbeat,ra0,ra1,ra2;
    reg streaming,alternate,stream0;
    reg [2:0] pipe_v;
    wire read0=begin_read || (streaming && !alternate);
    wire read1=pipe_v[2];
    wire [1:0] valid0,valid1,meta0;
    wire tail=(!FAST && retire_mask) ? valid0[0] : valid1[0];
    wire final_query=pass_idx || (mask && !retire_query[1]);
    wire save=tail && !final_query;
    assign out_valid=tail && final_query;
    assign out_tag=retire_query;
    assign out_idx=wbeat;

    generate for(h=0;h<2;h=h+1) begin: head
        wire install_k=h==0 ? load : south_k;
        wire install_v=h==0 ? load_v : south_v;
        wire [4:0] index=h==0 ? kv_addr : addr_down;
        wire [127:0] keys=h==0 ? k_in : k_down;
        wire [127:0] vals=h==0 ? v_in : v_down;
        wire [3:0] go;
        wire [6:0] phase;
        wire [63:0] q;
        wire [31:0] m0,l0,peak0,den0,peak1,den1;
        wire [127:0] u0,u1;
        reg [31:0] saved_m [0:3];
        reg [31:0] saved_l [0:3];
        wire [511:0] restored;
        wire [127:0] result=(!FAST && retire_mask) ? u0 : u1;
        wire [31:0] peak=(!FAST && retire_mask) ? peak0 : peak1;
        wire [31:0] den=(!FAST && retire_mask) ? den0 : den1;
        assign u_out[128*h+:128]=result;
        assign m_out[32*h+:32]=peak;
        assign l_out[32*h+:32]=den;
        always @(posedge clk) if(save && (&wbeat)) begin
            saved_m[retire_query]<=peak;
            saved_l[retire_query]<=den;
        end
        for(j=0;j<8;j=j+1) begin: carry
            wire selected=(save ? retire_query : read_query)==j/2;
            fakeram45_32x64 bank(.clk(clk),
                .ce_in(selected && (save || (pass_idx && read0))),.we_in(save),
                .addr_in(save ? wbeat : rbeat),.wd_in(result[(j%2)*64+:64]),
                .w_mask_in(~64'd0),.rd_out(restored[64*j+:64]));
        end
        kvfast_pe #(.FAST(FAST),.DELAY(6)) left(
            clk,reset,install_k,install_v,index,keys[63:0],vals[63:0],
            q_en,age[6:0],q_in[64*h+:64],go,phase,q,
            score_query,read0,rbeat,launch0,!pass_idx,1'b0,
            saved_m[query],saved_l[query],stream0,restored[128*restore_query+:128],
            meta0[h],valid0[h],m0,l0,peak0,den0,u0);
        kvfast_pe #(.FAST(FAST)) right(
            clk,reset,install_k,install_v,index,keys[127:64],vals[127:64],
            go,phase,q,,,,
            score_query,read1,ra2,launch1,1'b0,front_mask,
            m0,l0,valid0[h] && (FAST || !front_mask),u0,
            ,valid1[h],,,peak1,den1,u1);
    end endgenerate

    always @(posedge clk) begin
        if(reset) begin
            running<=0; finished<=0; mask<=0; one<=0; tick<=0;
            wave<=0; next_launch<=164; query<=0;
            streaming<=0; alternate<=0; rbeat<=0; wbeat<=0;
            pipe_v<=0; stream0<=0; front_mask<=0; read_mask<=0; retire_mask<=0;
        end else begin
            finished<=0;
            if(ready && start) begin
                running<=1; mask<=causal; one<=decode;
                tick<=0; next_launch<=164; query<=decode ? 3 : 0;
            end else if(running) tick<=tick+1'b1;
            wave<={wave[21:0],launch0};
            if(launch0) begin
                front_query<=query;
                front_mask<=bypass;
                if(&query) begin
                    query<=first1;
                    next_launch<=pass_idx ? 11'h7ff : q_start+131;
                end else begin
                    query<=query+1'b1;
                    next_launch<=next_launch+(FAST ? 32 : bypass ? 80 : 94);
                end
            end
            if(read_tag) begin read_query<=front_query; read_mask<=front_mask; end
            if(retire_tag) begin retire_query<=front_query; retire_mask<=front_mask; end
            stream0<=read0;
            pipe_v<={pipe_v[1:0],read0 && !read_mask};
            ra0<=rbeat; ra1<=ra0; ra2<=ra1;
            if(read0) begin
                restore_query<=read_query;
                rbeat<=rbeat+1'b1;
                streaming<=!(&rbeat);
                alternate<=!FAST && !(&rbeat);
            end else alternate<=0;
            if(tail) begin
                wbeat<=wbeat+1'b1;
                if((&wbeat) && (&retire_query) && pass_idx) begin
                    finished<=1; running<=0;
                end
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if(!reset) begin
        if(valid0[0]!==valid0[1] || valid1[0]!==valid1[1])
            $fatal(1,"Heads desynchronized");
        if(launch1 && !(&meta0)) $fatal(1,"Missing scalar state");
        if(save && pass_idx) $fatal(1,"Carry collision");
        if(save && (&wbeat) && (&retire_query) && tick!=end0-1)
            $fatal(1,"Wrong pass boundary");
    end
`endif
endmodule
