// Binary32, round-to-nearest-even. Subnormal operands are signed zeros.
// Rounded subnormal results flush to signed zero. NaNs canonicalized.
// Combinational data only: no clocks, flags, or fused contraction.
module fp32_mul(input [31:0] a, b, output [31:0] y);
    wire sign = a[31] ^ b[31];
    wire [7:0] ea = a[30:23], eb = b[30:23];
    wire za = ea == 0, zb = eb == 0;
    wire ia = &ea, ib = &eb;
    wire invalid = (ia && (|a[22:0] || zb)) || (ib && (|b[22:0] || za));
    wire [47:0] prod = {1'b1,a[22:0]} * {1'b1,b[22:0]};
    wire [23:0] main = prod[47] ? prod[47:24] : prod[46:23];
    wire guard_bit = prod[47] ? prod[23] : prod[22];
    wire sticky = (|prod[21:0]) || (prod[47] && prod[22]);
    wire [24:0] rounded = {1'b0,main} + (guard_bit && (sticky || main[0]));
    wire signed [9:0] exponent = $signed({2'b00,ea}) + $signed({2'b00,eb})
                                - 10'sd127 + $signed({9'b0,prod[47]});
    wire signed [9:0] final_exp = exponent + $signed({9'b0,rounded[24]});
    // At exponent zero, numbers within half a subnormal ulp of min-normal
    // round up to min-normal (ties to even). Avoid a second rounding.
    assign y = invalid ? 32'h7fc00000 :
               (ia || ib) ? {sign,8'hff,23'b0} :
               (za || zb) ? {sign,31'b0} :
               (final_exp >= 10'sd255) ? {sign,8'hff,23'b0} :
               (exponent == 0 && &main) ? {sign,8'h01,23'b0} :
               (exponent <= 0) ? {sign,31'b0} :
               {sign,final_exp[7:0],rounded[22:0]};
endmodule

module fp32_add(input [31:0] a, b, output [31:0] y);
    // Magnitude order ensures a nonnegative significand subtraction.
    wire swap = a[30:0] < b[30:0];
    wire [31:0] hi = swap ? b : a;
    wire [31:0] lo = swap ? a : b;
    wire [7:0] eh = hi[30:23], el = lo[30:23];
    wire sub = a[31] ^ b[31];
    wire invalid = (&eh && |hi[22:0]) || (&el && (|lo[22:0] || sub));
    wire [7:0] gap = eh - el;
    wire [4:0] distance = gap > 8'd27 ? 5'd27 : gap[4:0];
    // Keep guard/round/sticky below each 24-bit significand. Saturating
    // the alignment at 27 puts all remaining bits in the sticky region.
    wire [53:0] shifted = {1'b1,lo[22:0],30'b0} >> distance;
    wire [26:0] small_sig = {shifted[53:28],|shifted[27:0]};
    wire [26:0] large_sig = {1'b1,hi[22:0],3'b0};
    wire [27:0] magnitude = sub ? {1'b0,large_sig} - {1'b0,small_sig}
                                : {1'b0,large_sig} + {1'b0,small_sig};
    wire carry = magnitude[27];
    wire [26:0] sig = carry ? {magnitude[27:2],|magnitude[1:0]} : magnitude[26:0];

    // Five fixed shifts normalize cancellation. count is immaterial on zero.
    wire s16 = ~|sig[26:11];
    wire [26:0] v16 = s16 ? (sig << 16) : sig;
    wire s8 = ~|v16[26:19];
    wire [26:0] v8 = s8 ? (v16 << 8) : v16;
    wire s4 = ~|v8[26:23];
    wire [26:0] v4 = s4 ? (v8 << 4) : v8;
    wire s2 = ~|v4[26:25];
    wire [26:0] v2 = s2 ? (v4 << 2) : v4;
    wire s1 = ~v2[26];
    wire [26:0] norm = s1 ? (v2 << 1) : v2;
    wire [24:0] rounded = {1'b0,norm[26:3]} + (norm[2] && (|norm[1:0] || norm[3]));
    wire signed [9:0] exponent = $signed({2'b00,eh}) + $signed({9'b0,carry})
                               - $signed({5'b0,s16,s8,s4,s2,s1})
                               + $signed({9'b0,rounded[24]});
    assign y = invalid ? 32'h7fc00000 :
               (&eh) ? hi :
               (eh == 0) ? {a[31] & b[31],31'b0} :
               (el == 0) ? hi :
               (magnitude == 0) ? 32'b0 :
               (exponent >= 10'sd255) ? {hi[31],8'hff,23'b0} :
               (exponent <= 0) ? {hi[31],31'b0} :
               {hi[31],exponent[7:0],rounded[22:0]};
endmodule
