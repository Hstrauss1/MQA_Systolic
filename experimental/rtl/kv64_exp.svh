// Nonpositive exp for the FP64 functional model. The simulator and host
// math libraries need not choose the same last bit. Reduce by integer
// multiples of ln(2), then evaluate exp(-r) on [0, ln(2)) with 112
// fractional bits. Round the final quotient to nearest, ties to even.
// This is tested against Decimal.exp, not a proof over all binary64 inputs.
function automatic [63:0] negative_exp(input [63:0] x);
    reg [127:0] unit,ln2,r,total,term,one,rounded;
    reg [255:0] product;
    integer i,k,scale,bias,shift;
    begin
        scale=x[62:52];
        if(scale<963) negative_exp=64'h3ff0000000000000;
        else if(scale>=1033) negative_exp=64'b0;
        else begin
            one=128'b1;
            unit=one<<112;
            ln2=128'hb17217f7d1cf79abc9e3b39803f3;
            r={1'b1,x[51:0]};
            r=r<<(scale-963);
            k=0;
            for(i=10;i>=0;i=i-1) begin
                if(r>=(ln2<<i)) begin
                    r=r-(ln2<<i);
                    k=k+(1<<i);
                end
            end
            term=unit; total=unit;
            for(i=1;i<=30;i=i+1) begin
                product=term*r;
                term=(product>>112)/i;
                total=i[0] ? total-term : total+term;
            end
            bias=1022-k;
            shift=59;
            if(bias<=0) begin shift=shift+1-bias; bias=0; end
            rounded=total>>shift;
            if(total[shift-1] && (rounded[0] || (total & ((one<<(shift-1))-1))!=0))
                rounded=rounded+1;
            if(bias>0) rounded=rounded+((bias-1)* (one<<52));
            negative_exp=rounded[63:0];
        end
    end
endfunction
