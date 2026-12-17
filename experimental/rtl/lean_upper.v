// At a minimum 32-clock interval both score events fit in one scalar
// pipeline. The two W4 vector datapaths remain separate and fully overlap.
// Inputs are finite FP16. FP32 operations follow fast_vpu.v, including DAZ.
module lean_scalar(
    input wire clk, start, empty, identity,
    input wire [31:0] score, prior_m, prior_l,
    input wire subtract_phase, multiply_phase, add_phase,
    output reg [31:0] m,l,factor, output reg replace
);
    localparam ONE=32'h3f800000;
    wire [31:0] old_key=prior_m[31]? ~prior_m:prior_m^32'h80000000;
    wire [31:0] new_key=score[31]? ~score:score^32'h80000000;
    wire up=!identity && (empty || new_key>old_key);
    reg [31:0] high,low,den,delta,scaled,beta,saved;
    reg first,rise,skip;
    wire [31:0] difference,exp_factor,product,sum;
    fp32_add subtract(low,high^32'h80000000,difference);
    fp32_exp_pipe exponential(clk,delta,exp_factor);
    fp32_mul scale_den(den,rise ? exp_factor : ONE,product);
    fp32_add add_den(scaled,beta,sum);
    always @(posedge clk) begin
        if(start) begin
            high<=up ? score : prior_m;
            low<=up ? prior_m : score;
            den<=empty ? 0 : prior_l;
            first<=empty; rise<=up; skip<=identity;
        end
        if(subtract_phase) delta<=first || skip ? 0 : difference;
        if(multiply_phase) begin
            scaled<=product;
            beta<=rise ? ONE : exp_factor;
            saved<=first || skip ? 0 : exp_factor;
        end
        if(add_phase) begin
            m<=high; l<=skip ? den : sum;
            factor<=saved; replace<=rise;
        end
    end
endmodule

// Accept a complete vector starting at 'start'. The final output of the
// left column feeds the first input register of the right column directly.
module lean_vector(
    input wire clk,reset,start,
    input wire [31:0] factor,input wire replace,empty,identity,
    input wire [127:0] u,input wire [63:0] v,
    output wire [127:0] result
);
    function [31:0] widen;
        input [15:0] x;
        reg [10:0] f;
        reg [7:0] e;
        integer j;
        begin
            e={3'b0,x[14:10]}+8'd112;
            f={1'b0,x[9:0]};
            if(x[14:10]==0) begin
                e=113;
                for(j=0;j<10;j=j+1)
                    if(!f[10]) begin f=f<<1; e=e-1; end
                if(x[9:0]==0) e=0;
            end else if(&x[14:10]) e=255;
            widen={x[15],e,f[9:0],13'b0};
        end
    endfunction
    reg [4:0] count;
    reg [1:0] pipe;
    reg [31:0] scale;
    reg saved_replace,saved_empty,saved_identity;
    wire take=start || count!=0;
    wire up=start ? replace : saved_replace;
    wire clear=start ? empty : saved_empty;
    wire skip=start ? identity : saved_identity;
    always @(posedge clk) begin
        if(reset) begin count<=0; pipe<=0; end
        else begin
            if(start) begin
                scale<=factor; saved_replace<=replace; saved_empty<=empty; saved_identity<=identity;
            end
            if(take) count<=count+1'b1;
            pipe<={pipe[0],take};
        end
    end
    genvar j;
    generate for(j=0;j<4;j=j+1) begin : lane
        wire [31:0] old=clear ? 0 : u[32*j+:32];
        wire [31:0] value=skip ? 0 : widen(v[16*j+:16]);
        reg [31:0] operand,unit,rounded,delay_unit,last;
        wire [31:0] product,sum;
        fp32_mul mult(operand,scale,product);
        fp32_add add(rounded,delay_unit,sum);
        always @(posedge clk) begin
            if(take) begin
                operand<=up ? old : value;
                unit<=up ? value : old;
            end
            if(pipe[0]) begin rounded<=product; delay_unit<=unit; end
            if(pipe[1]) last<=sum;
        end
        assign result[32*j+:32]=last;
    end endgenerate
endmodule

module lean_upper #(parameter N=8)(
    input wire clk,reset,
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
    wire masked=q==k;
    lean_scalar shared_unit(clk,valid[0] || phase[8],valid[0] && base==0,phase[8] && masked,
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
    assign get1=(phase[16] || col!=0) && (phase[16] ? !masked : q_value!=k_value);
    assign key1=(phase[16] ? k : k_value)+1'b1;
    assign beat1=col;
    assign restore=get0 && key0!=0;
    assign commit=phase[20] || wr!=0;
    assign wq=phase[20] ? q : q_write;
    assign wk=(phase[20] ? k : k_write)+1'b1;
    assign wb=wr;
    wire [15:0] rq=phase[13] ? q : q_read;
    wire [127:0] link;
    wave_carry #(.N(N),.W(4)) carry(clk,reset,restore || extract,extract ? pos : rq,
        extract ? next_word : rd,commit,wq,wb,result,incoming);
    lean_vector left(clk,reset,phase[14],scale,replace,k==0,1'b0,incoming,v0,link);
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
