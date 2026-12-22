// Scaled physical test vehicle: 2 heads x 2 fixed KV pairs, 2 passes,
// d=128, four serial dot lanes per PE. Finite FP16 operands, separate
// FP32 operations, unscaled scores. Output is (m,l,U) for a shared external
// normalizer. This tile does not implement the functional FP64 model's
// idealized seven-clock full-width vector operation.
`timescale 1ns/1ps

module kvphy_mac (
    input wire clk,reset,clear,en,first,last,
    input wire [15:0] q,k,
    output reg full,
    output reg [31:0] acc
);
    function [31:0] widen;
        input [15:0] x;
        reg [10:0] frac;
        reg [7:0] exp;
        integer i;
        begin
            exp={3'b000,x[14:10]}+8'd112;
            frac={1'b0,x[9:0]};
            if(x[14:10]==0) begin
                exp=113;
                for(i=0;i<10;i=i+1)
                    if(!frac[10]) begin frac=frac<<1; exp=exp-1'b1; end
                if(x[9:0]==0) exp=0;
            end else if(&x[14:10]) exp=255;
            widen={x[15],exp,frac[9:0],13'b0};
        end
    endfunction
    reg pending,init,finish;
    reg [31:0] product;
    wire [31:0] mul,sum;
    fp32_mul mult(widen(q),widen(k),mul);
    fp32_add plus(init ? 32'b0 : acc,product,sum);
    always @(posedge clk) begin
        if(reset || clear) begin
            full<=0;
            pending<=0;
        end else begin
            pending<=en;
            if(en) begin
                init<=first;
                finish<=last;
                product<=mul;
            end
            if(pending) begin
                acc<=sum;
                if(finish) full<=1;
            end
        end
    end
endmodule

// One head and column. The synchronous K SRAM read and registered Q hop
// happen together. Each query owns one accumulator through the pass.
// For T=4 there is no need to copy completed scores to a separate FIFO.
module kvphy_pe (
    input wire clk,reset,load,
    input wire [4:0] addr,
    input wire [63:0] key,value,
    input wire [3:0] q_en,
    input wire [6:0] phase,
    input wire [63:0] q_in,
    output reg [3:0] q_en_r,
    output reg [6:0] phase_r,
    output reg [63:0] q_r,
    input wire [1:0] query,
    output wire full,
    input wire read_v,
    input wire [4:0] addr_v,
    input wire launch,first,
    input wire [31:0] m,l,
    input wire stream,
    input wire [127:0] u,
    output wire ready,accept,valid,
    output wire [31:0] m_out,l_out,
    output wire [127:0] u_out
);
    wire [63:0] k,v;
    fakeram45_32x64 ks(.clk(clk),.ce_in(load || (|q_en)),.we_in(load),
        .addr_in(load ? addr : phase[4:0]),.wd_in(key),
        .w_mask_in(~64'd0),.rd_out(k));
    fakeram45_32x64 vs(.clk(clk),.ce_in(load || read_v),.we_in(load),
        .addr_in(load ? addr : addr_v),.wd_in(value),
        .w_mask_in(~64'd0),.rd_out(v));
    always @(posedge clk) begin
        q_en_r<=reset ? 0 : q_en;
        phase_r<=phase;
        q_r<=q_in;
    end
    wire [3:0] complete;
    wire [127:0] scores;
    genvar j;
    generate for(j=0;j<4;j=j+1) begin: serial
        // At time t, lane j consumes element t-32*j. The low five
        // bits are the same in all lanes, so one K bank read suffices.
        wire [1:0] section=phase_r[6:5]-j;
        wire [6:0] elem={section,phase_r[4:0]};
        kvphy_mac mac(clk,reset,load,q_en_r[j],elem==0,elem==127,
                      q_r[16*j+:16],k[16*section+:16],complete[j],scores[32*j+:32]);
    end endgenerate
    assign full=complete[query];
    wire done_vpu;
    score_vpu #(.LANES(4)) upper(
        .clk(clk),.reset(reset),.start_valid(launch),.start_ready(ready),
        .first(first),.score(scores[32*query+:32]),.m_in(m),.l_in(l),
        .uv_valid(stream),.uv_ready(accept),.u_in(u),.v(v),
        .u_valid(valid),.u_ready(1'b1),.u_out(u_out),
        .done_valid(done_vpu),.done_ready(1'b1),.m_out(m_out),.l_out(l_out));
`ifndef SYNTHESIS
    always @(posedge clk) if(!reset) begin
        if(load && ((|q_en) || read_v)) $fatal(1,"KV collision");
        if(launch && (!ready || !full)) $fatal(1,"VPU launch hazard");
        if(stream && !accept) $fatal(1,"VPU stream missed");
    end
`endif
endmodule

// North: K lane j is element addr+32*j. V lane j is element 4*addr+j.
// West: one vector per head, lane j always carries logical query j.
// No backpressure. All requests are sampled on the next rising edge.
// The low half of each bus corresponds to head 0 or column 0.
module kvphy (
    input wire clk,reset,start,causal,decode,
    input wire [127:0] q_in,k_in,v_in,
    output wire ready,done,load,
    output reg pass_idx,
    output wire [4:0] kv_addr,
    output wire [3:0] q_en,
    output wire [27:0] q_idx,
    output wire out_valid,
    output wire [1:0] out_tag,
    output wire [4:0] out_idx,
    output wire [255:0] u_out,
    output wire [63:0] m_out,l_out
);
    localparam IDLE=0,LOAD=1,SOUTH=2,FEED=3,DRAIN=4,DONE=5;
    localparam WAIT_DOT=0,WAIT_ML=1,WAIT_RIGHT=2,STREAM=3,FLUSH=4;
    reg [2:0] state,upper;
    reg mask,one;
    reg [7:0] age;
    reg [1:0] query;
    reg [4:0] rbeat,wbeat;
    reg [3:0] pipeline;
    reg [4:0] ra0,ra1,ra2;
    reg alternate;
    wire [1:0] initial_query=one ? 2'd3 : (pass_idx && mask ? 2'd2 : 2'd0);
    assign ready=state==IDLE;
    assign done=state==DONE;
    assign load=state==LOAD;
    assign kv_addr=age[4:0];
    genvar j,h;
    generate for(j=0;j<4;j=j+1) begin: west
        assign q_en[j]=state==FEED && j>=initial_query && age>=32*j && age<32*j+128;
        assign q_idx[7*j+:7]=age-32*j;
    end endgenerate

    // The second row receives a registered copy of the exact same
    // north words. No reread of the external KV stream.
    reg south;
    reg [4:0] addr_down;
    reg [127:0] k_down,v_down;
    always @(posedge clk) begin
        south<=!reset && load;
        if(load) begin
            addr_down<=kv_addr;
            k_down<=k_in;
            v_down<=v_in;
        end
    end

    wire [3:0] full,vpu_ready;
    wire [1:0] accept0,accept1,valid0,valid1;
    wire bypass=mask && query=={pass_idx,1'b0};
    wire final_query=pass_idx || (mask && !query[1]);
    wire launch0=upper==WAIT_DOT && (state==FEED || state==DRAIN)
                 && (&full) && (&vpu_ready);
    wire launch1=upper==WAIT_ML && (&accept0) && !bypass;
    wire read0=upper==STREAM && !alternate;
    wire read1=pipeline[2] && !bypass;
    wire tail=bypass ? valid0[0] : valid1[0];
    wire save=tail && !final_query;
    assign out_valid=tail && final_query;
    assign out_tag=query;
    assign out_idx=wbeat;

    generate for(h=0;h<2;h=h+1) begin: head
        wire install=h==0 ? load : south;
        wire [4:0] index=h==0 ? kv_addr : addr_down;
        wire [127:0] keys=h==0 ? k_in : k_down;
        wire [127:0] vals=h==0 ? v_in : v_down;
        wire [3:0] go;
        wire [6:0] phase;
        wire [63:0] q;
        wire [31:0] m0,l0,m1,l1;
        wire [127:0] u0,u1;
        reg [31:0] saved_m [0:3];
        reg [31:0] saved_l [0:3];
        wire [511:0] restored;
        wire [127:0] result=bypass ? u0 : u1;
        wire [31:0] peak=bypass ? m0 : m1;
        wire [31:0] den=bypass ? l0 : l1;
        assign u_out[128*h+:128]=result;
        assign m_out[32*h+:32]=peak;
        assign l_out[32*h+:32]=den;
        always @(posedge clk) if(save && (&wbeat)) begin
            saved_m[query]<=peak;
            saved_l[query]<=den;
        end
        // 4 query slots x 128 FP32 elements, single-ported. Pass 0
        // writes only and pass 1 reads only. Scalar state is separate.
        for(j=0;j<8;j=j+1) begin: carry
            wire selected=query==j/2;
            fakeram45_32x64 bank(.clk(clk),
                .ce_in(selected && (save || (pass_idx && read0))),.we_in(save),
                .addr_in(save ? wbeat : rbeat),.wd_in(result[(j%2)*64+:64]),
                .w_mask_in(~64'd0),.rd_out(restored[64*j+:64]));
        end
        kvphy_pe left(
            clk,reset,install,index,keys[63:0],vals[63:0],
            q_en,age[6:0],q_in[64*h+:64],go,phase,q,
            query,full[2*h],read0,rbeat,launch0,!pass_idx,
            saved_m[query],saved_l[query],pipeline[0],restored[128*query+:128],
            vpu_ready[2*h],accept0[h],valid0[h],m0,l0,u0);
        kvphy_pe right(
            clk,reset,install,index,keys[127:64],vals[127:64],
            go,phase,q,,,,
            query,full[2*h+1],read1,ra2,launch1,1'b0,
            m0,l0,valid0[h] && !bypass,u0,
            vpu_ready[2*h+1],accept1[h],valid1[h],m1,l1,u1);
    end endgenerate

    // As soon as the left scalar (m,l) is ready, start the right
    // scalar stage. Stream 4-element numerators directly across the
    // row every other clock. The right V read leads its U beat by one.
    always @(posedge clk) begin
        if(reset) begin
            state<=IDLE; upper<=WAIT_DOT; age<=0; pass_idx<=0;
            mask<=0; one<=0; query<=0; rbeat<=0; wbeat<=0;
            pipeline<=0; alternate<=0;
        end else begin
            pipeline<={pipeline[2:0],read0};
            ra0<=rbeat; ra1<=ra0; ra2<=ra1;
            case(state)
                IDLE: if(start) begin
                    mask<=causal; one<=decode;
                    state<=LOAD; pass_idx<=0; age<=0;
                end
                LOAD: if(&age[4:0]) state<=SOUTH;
                      else age<=age+1'b1;
                SOUTH: begin
                    state<=FEED;
                    query<=initial_query;
                    age<={1'b0,initial_query,5'b0};
                end
                FEED: if(age==223) state<=DRAIN;
                      else age<=age+1'b1;
                DONE: state<=IDLE;
                default: ;
            endcase
            case(upper)
                WAIT_DOT: if(launch0) upper<=WAIT_ML;
                WAIT_ML: if(&accept0) upper<=bypass ? STREAM : WAIT_RIGHT;
                WAIT_RIGHT: if(&accept1) upper<=STREAM;
                STREAM: begin
                    alternate<=~alternate;
                    if(read0) begin
                        if(&rbeat) begin upper<=FLUSH; alternate<=0; end
                        rbeat<=rbeat+1'b1;
                    end
                end
                default: ;
            endcase
            if(tail) begin
                wbeat<=wbeat+1'b1;
                if(&wbeat) begin
                    upper<=WAIT_DOT;
                    if(&query) begin
                        if(pass_idx) state<=DONE;
                        else begin state<=LOAD; pass_idx<=1; age<=0; end
                    end else query<=query+1'b1;
                end
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if(!reset) begin
        if(valid0[0]!==valid0[1] || valid1[0]!==valid1[1])
            $fatal(1,"Heads desynchronized");
        if(!bypass && valid0[0]!==pipeline[3]) $fatal(1,"Right V misaligned");
        if(tail && (&wbeat) && (&query) && state!=DRAIN) $fatal(1,"Live reload");
        if(save && pass_idx) $fatal(1,"Carry collision");
    end
`endif
endmodule
