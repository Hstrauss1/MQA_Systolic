# Nonpositive binary32 exponential for online softmax

[fp32_exp.v](fp32_exp.v) implements a combinational approximation to exp(x) on x ≤ 0. [fp32_exp_pipe.v](fp32_exp_pipe.v) implements the same calculation in five register stages. Both use synthesizable unsigned fixed-point arithmetic, shifts and a constant table.

## Integration

The softmax caller subtracts the updated maximum from a score or the old maximum before calling the exponential. Negative infinity maps to +0, both signed zeros map to 1, positive values including +infinity clamp to 1, and NaNs return canonical quiet NaN 0x7fc00000. Normalized outputs smaller than the binary32 normal range are flushed to +0. Masked lanes and an all-masked row need explicit caller logic to avoid subtracting two negative infinities.

The pipeline accepts one value per rising edge and always advances. If the input is sampled at edge k, its result appears just after edge k+4. A downstream register can capture it at k+5. The five stages respectively compute the constant product, perform range reduction and table lookup, calculate the inner slope, multiply the outer correction, and round and pack. There is no internal ready, valid or reset. Shift a valid bit and associated metadata five stages in parallel, discard the first four outputs after startup, and reserve capacity before launching work that may face downstream stalls. A dependent softmax recurrence may need extra cycles or independent streams to maintain full issue rate.

## Approximation

For a finite negative input, reduce the magnitude to r = −x log₂(e) and form 2⁻ʳ. The multiplier constant 0xb8aa3b29 represents log₂(e) in unsigned Q1.31. Shift its product with the 24-bit significand into Q8.28, truncating the low bits. Inputs with |x| below 2⁻²⁸ return 1 directly. For |x| ≥ 128 or integer part of r ≥ 126, return +0. This cuts the negative tail near x = −87.33654, where the exact result is about 1.18 × 10⁻³⁸.

Write r = k + (j + t)/128 with integer k, table index j from 0 to 127, and t in [0, 1) represented by the remaining 21 bits. Set A = 2^(−j/128) and h = ln(2)/128. Each 62-bit table entry holds the rounded Q28 coefficients A, A·h and A·h²/2 in fields of 29, 21 and 12 bits. The table uses 7,936 logical bits. Evaluate

```text
exp(x) ≈ 2^(-k) × [A − t × (A·h − t × A·h²/2)]
```

Round each fixed-point product to the nearest Q28 value, with ties upward. Packing rounds the fractional factor to 24 significant bits and accounts for a possible carry to 1. The quadratic's unquantized absolute remainder is bounded by h³/6, about 2.65 × 10⁻⁸. Coefficient, reduction and output rounding contribute additional error. These units implement neither general positive exponentials nor IEEE correctly rounded transcendental operations.

## Validation

Run from the checkout root with Icarus on PATH. On the standalone Windows Icarus package append `--windows-library <path-to-Library>` to each command.

```powershell
python -B experimental/rtl/check_exp.py
python -B experimental/rtl/check_exp_pipe.py
```

The first test simulates 101,238 distinct binary32 inputs. It covers neighbors of the segment boundaries and interior midpoints through the normal-output range, exponent transitions, seeded random inputs, clamp values and special encodings. Python evaluates the decoded inputs with double-precision `math.exp`. Sample maxima were **6.003 × 10⁻⁸ absolute error**, **1.017 × 10⁻⁷ relative error** on the normal-output domain and **one binary32 ULP** from the rounded reference on that domain. The tail check included 7,596 inputs. The second test shuffles the same set and compares each pipeline output with the delayed combinational result, including the final four samples during drain. All 101,238 matched bit for bit.

The two RTL modules duplicate the table so they can be compiled independently. Regenerate both from the same coefficient rule after any change and rerun both tests. These sampled checks do not prove exhaustive equivalence, long-sequence attention accuracy, or physical clock frequency.
