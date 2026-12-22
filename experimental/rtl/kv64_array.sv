// KV-stationary MQA. Words enter once at the north edge. Each head receives
// its own Q on the west edge. One external Q read per active pass. The
// on-tile carry store is indexed by (head,absolute_query) across reloads.
`timescale 1ns/1ps
module kv64_array #(
    parameter H=4,C=16,P=2,D=128,L=4,UPPER=7,
    parameter HOP=1, GAP=(D+L-1)/L
)(
    input wire clk,reset,start,causal,decode,enable,
    output wire ready,done,
    output wire [15:0] key_base,
    output wire load, output wire [15:0] kv_word,
    input wire [C*64-1:0] k_in,v_in,
    output wire [L-1:0] q_en,
    output wire [L*16-1:0] q_tag,q_word,
    input wire [H*L*64-1:0] q_in,
    output wire [H-1:0] out_valid,
    output wire [H*16-1:0] out_index,
    output wire [H*D*64-1:0] out_bits
);
    localparam T=C*P, S=(D+2)*64;
    localparam IDLE=0,LOAD=1,ISSUE=2,DRAIN=3,FINISH=4;
    reg [2:0] phase;
    reg [15:0] element,base;
    reg mask,one;
    reg [31:0] age;
    assign key_base=base;
    assign ready=phase==IDLE;
    assign done=phase==FINISH;
    assign load=phase==LOAD;
    assign kv_word=element;
    wire [15:0] first_q=one ? T-1 : (mask ? base : 0);
    // Stagger distinct serial MAC lanes. Q data on inactive lanes is ignored.
    genvar i,h,c;
    generate for(i=0;i<L;i=i+1) begin: lanes
        wire [31:0] local_age=age-i*GAP;
        wire [31:0] ordinal=(local_age/(GAP*L))*L+i;
        wire [31:0] offset=local_age%(GAP*L);
        assign q_en[i]=phase==ISSUE && age>=i*GAP && ordinal<T-first_q && offset<D;
        assign q_tag[16*i+:16]=first_q+ordinal;
        assign q_word[16*i+:16]=offset;
    end endgenerate

    wire [H-1:0] tail;
    always @(posedge clk) begin
        if(reset) begin
            phase<=IDLE; age<=0; element<=0; base<=0; mask<=0; one<=0;
        end else if(enable) case(phase)
            IDLE: if(start) begin
                mask<=causal; one<=decode;
                element<=0; base<=0; phase<=LOAD;
            end
            LOAD: if(element==D-1) begin
                element<=0; age<=0; phase<=ISSUE;
            end else element<=element+1;
            ISSUE: if(age==(T-first_q-1)*GAP+D-1) phase<=DRAIN;
                   else age<=age+1;
            DRAIN: if(tail[H-1]) begin
                if(base+C==T) phase<=FINISH;
                else begin base<=base+C; phase<=LOAD; end
            end
            FINISH: phase<=IDLE;
            default: phase<=IDLE;
        endcase
    end

    wire [C-1:0] south_load[0:H];
    wire [16*C-1:0] south_word[0:H];
    wire [64*C-1:0] south_k[0:H],south_v[0:H];
    assign south_load[0]={C{load}};
    assign south_word[0]={C{kv_word}};
    assign south_k[0]=k_in;
    assign south_v[0]=v_in;

    function automatic [64*D-1:0] normalize(input [S-1:0] state);
        integer b;
        real denom;
        begin
            denom=$bitstoreal(state[64+:64]);
            for(b=0;b<D;b=b+1)
                normalize[64*b+:64]=$realtobits($bitstoreal(state[64*(b+2)+:64])/denom);
        end
    endfunction

    generate for(h=0;h<H;h=h+1) begin: row
        // Delay each independent head by one extra hop to match the
        // downward installation of K and V. Never reread KV per head.
        reg [L-1:0] qmask[0:h];
        reg [16*L-1:0] ids[0:h],pos[0:h];
        reg [64*L-1:0] data[0:h];
        integer n;
        always @* begin
            qmask[0]=q_en; ids[0]=q_tag; pos[0]=q_word;
            data[0]=q_in[h*L*64+:L*64];
        end
        for(c=1;c<=h;c=c+1) begin: skew
            always @(posedge clk)
                if(reset) qmask[c]<=0;
                else if(enable) begin
                    qmask[c]<=qmask[c-1]; ids[c]<=ids[c-1];
                    pos[c]<=pos[c-1]; data[c]<=data[c-1];
                end
        end
        wire [L-1:0] go[0:C];
        wire [16*L-1:0] qi[0:C],idx[0:C];
        wire [64*L-1:0] q[0:C];
        wire state_valid[0:C];
        wire [15:0] id[0:C],restore[0:C-1];
        wire [S-1:0] state[0:C];
        reg [S-1:0] saved[0:T-1];
        assign go[0]=qmask[h]; assign qi[0]=ids[h];
        assign idx[0]=pos[h]; assign q[0]=data[h];
        assign state_valid[0]=0; assign id[0]=0;
        assign state[0]=base==0 ? {S{1'b0}} : saved[restore[0]];
        for(c=0;c<C;c=c+1) begin: col
            localparam W=L*(1+16+16+64);
            wire [W-1:0] forward;
            if(HOP==1 || c==C-1) begin: direct
                assign {go[c+1],qi[c+1],idx[c+1],q[c+1]}=forward;
            end else begin: retime
                reg [W-1:0] pipe[0:HOP-2];
                integer s;
                always @(posedge clk) begin
                    if(reset) begin
                        for(s=0;s<HOP-1;s=s+1) pipe[s]<=0;
                    end else if(enable) begin
                        pipe[0]<=forward;
                        for(s=1;s<HOP-1;s=s+1) pipe[s]<=pipe[s-1];
                    end
                end
                assign {go[c+1],qi[c+1],idx[c+1],q[c+1]}=pipe[HOP-2];
            end
            kv64_cell #(.D(D),.L(L),.C(C),.COL(c),.HEAD(h),.UPPER(UPPER),.HOP(HOP)) pe(
                clk,reset,enable,south_load[h][c],south_word[h][c*16+:16],
                south_k[h][c*64+:64],south_v[h][c*64+:64],
                south_load[h+1][c],south_word[h+1][c*16+:16],
                south_k[h+1][c*64+:64],south_v[h+1][c*64+:64],
                go[c],qi[c],idx[c],q[c],forward[W-1-:L],forward[96*L-1-:16*L],
                forward[80*L-1-:16*L],forward[64*L-1:0],
                base,mask,state_valid[c],id[c],state[c],
                state_valid[c+1],id[c+1],state[c+1],restore[c]);
        end
        wire finished=(base+C==T) || (mask && id[C]<base+C);
        assign tail[h]=state_valid[C] && id[C]==T-1;
        always @(posedge clk) if(enable && !reset && state_valid[C] && !finished)
            saved[id[C]]<=state[C];
        assign out_valid[h]=state_valid[C] && finished;
        assign out_index[h*16+:16]=id[C];
        assign out_bits[h*D*64+:D*64]=out_valid[h] ? normalize(state[C]) : 0;
    end endgenerate
`ifndef SYNTHESIS
    initial if(H<1 || C<1 || P<1 || T>65535 || L<1 || UPPER<2 || GAP<UPPER || HOP<1 || HOP>UPPER)
        $fatal(1,"unsupported geometry or issue interval");
`endif
endmodule
