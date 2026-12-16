`timescale 1ns/1ps
// The existing SRAM-pair bench verifies the original schedule. The DUT
// here receives exactly the same traffic and must match every active beat.
module tb_cluster #(parameter W=4,H=1,C=4,K=2,N=2*C,F=W);
    localparam S=W/4,BANKS=(W==4 ? 3 : 4),LINKS=(C-1)*2*S,LOC=C*H*BANKS;
    tb_cached_pair #(.W(W),.H(H),.C(C),.N(N),.F(F),.S(1)) base();
    wire clk=base.clk;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] q_index,out_index;
    wire [32*H-1:0] out_m,out_l;
    wire [128*H-1:0] out_u;
    cached_cluster #(.W(W),.H(H),.C(C),.K(K),.N(N),.F(F)) dut(
        .clk(clk),.reset(base.reset),.n_tokens(base.n_tokens),.start_valid(base.start_valid),
        .kv_valid(base.kv_valid),.k_in(base.k_in),.v_in(base.v_in),.q_in(base.q_in),
        .q_valid(base.q_valid),.out_ready(base.out_ready),.*);
    wire [LINKS-1:0] en,wr,original_en,original_wr;
    wire [LOC-1:0] pe_en,pe_wr;
    genvar i,j,b,g,m;
    generate
        for(i=0;i<C;i=i+1) begin : column
            always @(posedge clk) if(!base.reset && base.enabled[i]) begin
                if(base.dut.take_q && dut.k[i]!==base.k[i]) $fatal(1,"bad K operand");
                if(base.dut.take_uv && dut.v[i]!==base.v[i]) $fatal(1,"bad V operand");
            end
            for(j=0;j<H;j=j+1) begin : head
                for(b=0;b<BANKS;b=b+1) begin : pe_mem
                    localparam L=(i*H+j)*BANKS+b;
                    assign pe_en[L]=dut.column[i].head[j].pe.state_bank[b].mem.ce_in;
                    assign pe_wr[L]=dut.column[i].head[j].pe.state_bank[b].mem.we_in;
                end
            end
        end
        for(i=0;i<C-1;i=i+1) begin : link
            for(b=0;b<2;b=b+1) begin : stripe
                for(m=0;m<S;m=m+1) begin : lane
                    localparam L=(i*2+b)*S+m;
                    assign original_en[L]=base.dut.column[i].synchronous_relay.hop.stripe[b].bank[m].mem.ce_in;
                    assign original_wr[L]=base.dut.column[i].synchronous_relay.hop.stripe[b].bank[m].mem.we_in;
                end
            end
        end
        for(g=0;g<(C+K-1)/K;g=g+1) begin : ring
            localparam START=g==0 ? 1 : g*K;
            localparam END=(g+1)*K<C ? (g+1)*K : C;
            for(i=0;i<END-START;i=i+1) begin : bank
                for(b=0;b<2;b=b+1) begin : stripe
                    for(m=0;m<S;m=m+1) begin : lane
                        localparam L=((START-1+i)*2+b)*S+m;
                        assign en[L]=dut.cluster[g].window.bank[i].storage.stripe[b].bank[m].mem.ce_in;
                        assign wr[L]=dut.cluster[g].window.bank[i].storage.stripe[b].bank[m].mem.we_in;
                    end
                end
            end
        end
    endgenerate
    integer cr,cw,rr,rw,pr,pw,sr,sw,r;
    always @(posedge clk) if(!base.reset) begin
        if({start_ready,kv_ready,q_ready,out_valid,done} !==
           {base.start_ready,base.kv_ready,base.q_ready,base.out_valid,base.done})
            $fatal(1,"external handshake timing");
        if(q_ready && q_index!==base.q_index) $fatal(1,"Q tag");
        if(out_valid && {out_index,out_meta,out_last,out_m,out_l,out_u}!==base.packet)
            $fatal(1,"payload or tag disagreement");
        if({dut.slot,dut.launch,dut.take_q,dut.take_uv,dut.key_done} !==
           {base.dut.slot,base.dut.launch,base.dut.take_q,base.dut.take_uv,base.dut.key_done})
            $fatal(1,"internal slot timing");
        if(start_ready && base.start_valid) begin
            cr=0;cw=0;rr=0;rw=0;pr=0;pw=0;sr=0;sw=0;
        end
        if(dut.source[0].broadcast.read_k || dut.source[0].broadcast.read_v) sr=sr+F/4;
        if(dut.source[1].broadcast.read_k || dut.source[1].broadcast.read_v) sr=sr+F/4;
        if(dut.kv_write) sw=sw+F/2;
        for(r=0;r<LINKS;r=r+1) begin
            if(en[r]) begin
                if(wr[r]) cw=cw+1; else cr=cr+1;
            end
            if(original_en[r]) begin
                if(original_wr[r]) rw=rw+1; else rr=rr+1;
            end
        end
        for(r=0;r<LOC;r=r+1) if(pe_en[r]) begin
            if(pe_wr[r]) pw=pw+1; else pr=pr+1;
        end
        if(out_valid && base.out_ready && out_last && out_index==C)
            $display("COUNTS %0d %0d %0d %0d %0d %0d %0d %0d",cr,cw,rr,rw,pr,pw,sr,sw);
    end
endmodule
