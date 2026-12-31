`timescale 1ns/1ps
// Scaled fused tiled control only. H=2, T=4, d=128, two sites per head.
// Both sites use the existing kvbase_dot and the same fast upper PE as
// the KV experiment. Each Q, K and V enters once. load selects K and
// load_v selects V on the shared address. At most two 128b reads per
// clock. One result port carries 4 FP32 lanes/head plus matching M,L.
//
// The two sites run 38-clock slots. In causal mode site 1 trails by
// 32 clocks, so final vectors need no queue. Dense uses a two-slot skew
// to avoid both sites needing a read AND write bank at the same time.
//                  0     1     2     3     4
// causal site 0   Q2K0  Q2K1  Q2K2  Q1K0  Q1K1
// causal site 1   Q0K0  Q3K0  Q3K1  Q3K2  Q3K3
// dense site i processes Qi then Qi+2. Decode uses Q3 on site 0.
module kvfastbase(
    input wire clk,reset,start,causal,decode,
    input wire [127:0] q_in,k_in,v_in,
    output wire ready, output reg done, output wire load,load_v,pass_idx,
    output wire [4:0] kv_addr,
    output wire q_en,output wire [1:0] q_tag,output wire [4:0] q_idx,
    output wire out_valid,output wire [1:0] out_tag,output wire [4:0] out_idx,
    output wire [255:0] u_out,output wire [63:0] m_out,l_out
);
    reg busy,mask,one;
    reg [6:0] delay_1;
    reg [5:0] age[0:1];
    reg [3:0] slot[0:1];
    wire [3:0] jobs=one ? 4 : mask ? 5 : 8;
    wire [1:0] live={busy && !one && delay_1==0,busy};
    wire [1:0] fetch,launch,ask,vec,read_u,write_u,send;
    wire [1:0] cq[0:1],ck[0:1],rd_bank[0:1],wr_bank[0:1];
    reg [1:0] rq[0:1],rk[0:1],wq[0:1],wk[0:1];
    wire [4:0] ri[0:1],wi[0:1];
    wire [63:0] keys[0:3],vals[0:3];
    wire [255:0] accum[0:2],result[0:1];
    wire [63:0] peak[0:1],den[0:1];
    assign ready=!reset && !busy && !done;
    assign q_en=|ask;
    assign q_tag=ask[1] ? cq[1] : cq[0];
    assign q_idx=ask[1] ? age[1][4:0] : age[0][4:0];
    assign out_valid=|send;
    assign out_tag=send[1] ? wq[1] : wq[0];
    assign out_idx=send[1] ? wi[1] : wi[0];
    assign u_out=send[1] ? result[1] : result[0];
    assign m_out=send[1] ? peak[1] : peak[0];
    assign l_out=send[1] ? den[1] : den[0];
    always @(posedge clk) begin
        if(reset) begin
            busy<=0; done<=0; mask<=0; one<=0; delay_1<=0;
        end else begin
            done<=0;
            if(start && ready) begin
                busy<=1; mask<=causal; one<=decode;
                delay_1<=causal ? 32 : 76;
            end else if(busy) begin
                if(delay_1!=0) delay_1<=delay_1-1'b1;
                if(out_valid && out_tag==3 && out_idx==31) begin
                    busy<=0; done<=1;
                end
            end
        end
    end

    // At t=0,76 site 0 consumes K0,K2 directly while filling the shared
    // banks. Its corresponding V reads start 44 clocks later. These four
    // 32-beat transfers do not overlap. K1/K3 and V1/V3 use the high half.
    assign load=fetch[0] && (slot[0]==0 || slot[0]==2);
    assign load_v=vec[0] && (slot[0]==1 || slot[0]==3);
    assign pass_idx=slot[0][1];
    assign kv_addr=load_v ? ri[0] : age[0][4:0];
    genvar b,c,h;
    generate
        for(b=0;b<4;b=b+1) begin: kv
            wire kw=load && pass_idx==(b/2);
            wire vw=load_v && pass_idx==(b/2);
            wire kr0=fetch[0] && !load && ck[0]==b;
            wire kr1=fetch[1] && ck[1]==b;
            wire vr0=vec[0] && !load_v && rk[0]==b;
            wire vr1=vec[1] && rk[1]==b;
            fakeram45_32x64 ks(
                .clk(clk),.ce_in(kw || kr0 || kr1),.we_in(kw),
                .addr_in(kr1 ? age[1][4:0] : age[0][4:0]),
                .wd_in(k_in[(b%2)*64+:64]),.w_mask_in(~64'd0),.rd_out(keys[b]));
            fakeram45_32x64 vs(
                .clk(clk),.ce_in(vw || vr0 || vr1),.we_in(vw),
                .addr_in(vr1 ? ri[1] : ri[0]),
                .wd_in(v_in[(b%2)*64+:64]),.w_mask_in(~64'd0),.rd_out(vals[b]));
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset) begin
                if((kw && (kr0 || kr1)) || (kr0 && kr1)) $fatal(1,"K port collision");
                if((vw && (vr0 || vr1)) || (vr0 && vr1)) $fatal(1,"V port collision");
            end
`endif
        end

        // Three rotating 256b state vectors (12 single-port 64b macros).
        // Each read and write may address a different word in its bank.
        for(b=0;b<3;b=b+1) begin: rotating
            wire r0=read_u[0] && rd_bank[0]==b;
            wire r1=read_u[1] && rd_bank[1]==b;
            wire w0=write_u[0] && wr_bank[0]==b;
            wire w1=write_u[1] && wr_bank[1]==b;
            wire [4:0] addr=w1 ? wi[1] : w0 ? wi[0] : r1 ? ri[1] : ri[0];
            wire [255:0] wd=w1 ? result[1] : result[0];
            for(h=0;h<4;h=h+1) begin: part
                fakeram45_32x64 us(
                    .clk(clk),.ce_in(r0 || r1 || w0 || w1),.we_in(w0 || w1),
                    .addr_in(addr),.wd_in(wd[64*h+:64]),.w_mask_in(~64'd0),
                    .rd_out(accum[b][64*h+:64]));
            end
`ifdef SRAM_CHECK
            always @(posedge clk) if(!reset)
                if((r0 && r1) || (w0 && w1) || ((r0 || r1) && (w0 || w1)))
                    $fatal(1,"1RW state bank %d collision",b);
`endif
        end

        for(c=0;c<2;c=c+1) begin: site
            wire [3:0] s=slot[c];
            wire [5:0] a=age[c];
            wire triangular=mask && !one;
            assign cq[c]=one ? 3 : !mask ? {s[2],c!=0} :
                         c==0 ? (s<3 ? 2 : 1) : (s==0 ? 0 : 3);
            assign ck[c]=!triangular ? s[1:0] :
                         c==0 ? (s<3 ? s : s-3) : (s==0 ? 0 : s-1);
            assign fetch[c]=live[c] && s<jobs && a<32;
            assign ask[c]=fetch[c] && ck[c]==0;
            assign launch[c]=live[c] && s<jobs && a==37;
            // t=37 scalar launch. t=44 SRAM read, t=45 register,
            // t=46 vector input, t=49 output. The last five outputs
            // cross the following slot boundary, so keep a separate tag.
            assign vec[c]=live[c] && s>0 && s<=jobs && a>=6;
            assign ri[c]=a-6'd6;
            assign wi[c]=a>=11 ? a-6'd11 : a+6'd27;
            always @(posedge clk) begin
                if(reset || !live[c]) begin age[c]<=0; slot[c]<=0; end
                else if(a==37) begin age[c]<=0; slot[c]<=s+1'b1; end
                else age[c]<=a+1'b1;
                if(launch[c]) begin rq[c]<=cq[c]; rk[c]<=ck[c]; end
                if(a==6) begin wq[c]<=rq[c]; wk[c]<=rk[c]; end
            end
            // Bank sequence after each nonfinal step. Dense/decode 2,0,1.
            // Causal Q2 uses 2,0. Q1 uses 0. Q3 uses 1,2,1. Q0 is final.
            assign rd_bank[c]=!triangular ? (rk[c]==1 ? 2 : rk[c]==2 ? 0 : 1) :
                c==0 ? ((rq[c]==2 && rk[c]==1) ? 2 : 0) : (rk[c]==2 ? 2 : 1);
            assign wr_bank[c]=!triangular ? (wk[c]==0 ? 2 : wk[c]==1 ? 0 : 1) :
                c==0 ? ((wq[c]==2 && wk[c]==0) ? 2 : 0) : (wk[c]==1 ? 2 : 1);
            wire final_step=wk[c]==(triangular ? wq[c] : 2'd3);
            wire [1:0] wrote;
            assign read_u[c]=vec[c] && rk[c]!=0;
            assign write_u[c]=wrote[0] && !final_step;
            assign send[c]=wrote[0] && final_step;

            reg direct_q,direct_k,direct_v,ret;
            reg [63:0] held_k,held_v,val;
            reg [1:0] held_key,held_bank;
            reg [255:0] prior;
            always @(posedge clk) begin
                direct_q<=ask[c];
                direct_k<=c==0 && load;
                direct_v<=c==0 && load_v;
                if(c==0 && load) held_k<=k_in[63:0];
                if(c==0 && load_v) held_v<=v_in[63:0];
                ret<=!reset && vec[c];
                held_key<=rk[c]; held_bank<=rd_bank[c];
                if(ret) begin
                    val<=direct_v ? held_v : vals[held_key];
                    prior<=held_key==0 ? 0 : accum[held_bank];
                end
            end
            for(h=0;h<2;h=h+1) begin: head
                wire [63:0] q_word;
                reg [63:0] q_hold;
                always @(posedge clk) if(ask[c]) q_hold<=q_in[64*h+:64];
                fakeram45_32x64 qs(
                    .clk(clk),.ce_in(fetch[c]),.we_in(ask[c]),
                    .addr_in(a[4:0]),.wd_in(q_in[64*h+:64]),
                    .w_mask_in(~64'd0),.rd_out(q_word));
                wire [31:0] score,m,l;
                kvbase_dot dot(
                    .clk(clk),.reset(reset),.fetch(fetch[c]),.beat(a[4:0]),
                    .q(direct_q ? q_hold : q_word),
                    .k(direct_k ? held_k : keys[ck[c]]),.score(score));
                wire can_start,meta,uv;
                kvfast_vpu vpu(
                    .clk(clk),.reset(reset),.start_valid(launch[c]),
                    .first(ck[c]==0),.identity(1'b0),.score(score),
                    .m_in(m),.l_in(l),.u_in(prior[128*h+:128]),.v(val),
                    .start_ready(can_start),.meta_valid(meta),.m_out(m),.l_out(l),
                    .uv_ready(uv),.u_valid(wrote[h]),.u_out(result[c][128*h+:128]),
                    .out_m(peak[c][32*h+:32]),.out_l(den[c][32*h+:32]));
`ifdef SRAM_CHECK
                always @(posedge clk) if(!reset) begin
                    if(launch[c] && (!can_start || ^score===1'bx))
                        $fatal(1,"Invalid launch");
                    if(uv && (^val===1'bx || ^prior===1'bx)) $fatal(1,"Invalid U,V");
                    if(wrote[h] && ^result[c]===1'bx) $fatal(1,"Invalid update");
                    if(wrote[h]!==wrote[0]) $fatal(1,"Head skew");
                end
`endif
            end
        end
    endgenerate
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset) begin
        if(&ask || (load && load_v)) $fatal(1,"Input conflict");
        if(&send) $fatal(1,"Output conflict");
    end
`endif
endmodule
