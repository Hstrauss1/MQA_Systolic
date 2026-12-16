# Long-context numerical audit of the wide attention PE

**Both widths passed every prefix of an 8,192-key Gaussian stream and missed tolerance on 1,224 prefixes of an equally long rising-score stream.** A 4,096-key input with individually tiny weights also exposed lost probability mass. Rearranging just three dot-product terms determined which width failed a separate cancellation test.

## Results

The error columns give the largest absolute difference across the 128 normalized components. The failure columns count prefixes outside the mixed tolerance below, separately for C4 and C8.

| Source | Fixture | Keys | Final C4 | Final C8 | Worst prefix C4 | Worst prefix C8 | Failed C4 / C8 |
|---|---|---:|---:|---:|---:|---:|---:|
| RTL | Gaussian | 8,192 | 2.15e-7 | 1.86e-7 | 5.91e-7 | 5.54e-7 | 0 / 0 |
| RTL | Rising max | 8,192 | 7.25e-6 | 7.25e-6 | 7.26e-6 | 7.26e-6 | 1,224 / 1,224 |
| RTL | Tiny tail | 4,096 | 3.97e-4 | 3.97e-4 | 3.97e-4 | 3.97e-4 | 3,715 / 3,715 |
| RTL | C4 cancellation | 1,024 | 4.42e-2 | 9.61e-8 | 4.42e-2 | 9.61e-8 | 512 / 0 |
| RTL | C8 cancellation | 1,024 | 6.15e-8 | 4.42e-2 | 8.28e-8 | 4.42e-2 | 0 / 512 |
| RTL | Late maximum with stalls | 2,049 | 0 | 0 | 3.36e-7 | 3.36e-7 | 0 / 0 |
| RTL | Equal logits | 4,096 | 6.46e-9 | 6.46e-9 | 1.67e-8 | 1.67e-8 | 0 / 0 |
| Software | Gaussian | 32,768 | 1.34e-7 | 1.44e-7 | 3.59e-7 | 4.49e-7 | 0 / 0 |
| Software | Rising max | 32,768 | 8.91e-7 | 8.91e-7 | 3.46e-6 | 3.46e-6 | 0 / 0 |
| Software | Tiny tail | 32,768 | 2.50e-3 | 2.50e-3 | 2.50e-3 | 2.50e-3 | 32,374 / 32,374 |

Icarus processed 57,346 keys across 14 runs. All 7,512,326 raw binary32 words matched the FP32 model. The software rows use the same model on additional synthetic inputs. Each length regenerates its values, so different lengths can yield different errors on their shared key prefix.

Gaussian inputs are seeded independent standard-normal samples rounded to binary16. The late-maximum case sets every query component to 1 and every component of the last key to 16, creating a final score near 181. Random input gaps and output backpressure exercise handshakes and the testbench checks that stalled results stay fixed. The equal-logit case sets every key to zero.

## Causes and one mitigation to investigate

- **Repeated rescaling.** Score `i / (2048 sqrt(128))` increases at every key. The first value component changes from +1 to −1 halfway through. At 8,192 keys its reference is −0.08815889 and the observed result is −0.08815164. This component first misses at prefix 6,969. Dense FP64 recomputation with the rounded scores alone gives just 1.50e-9 final error. All 8,192 LUT factors agree with rounding the double-precision exponential to FP32. Widening only the state arithmetic still leaves 7.48e-6 error. The small rounding bias of repeated FP32 scale factors is enough to matter here.
- **Lost probability mass.** The first score is zero. All remaining scores are −196/√128. Each late weight is about 2.99e-8, below the FP32 half-ULP at 1. The RTL denominator stays at 1 even though the reference reaches 1.00012260 at 4,096 keys. That run first misses at prefix 382 and ends with 124 of 128 components outside tolerance. Using FP64 state arithmetic with the same rounded factors cuts the final maximum error from 3.97e-4 to 1.49e-10. The late weights are normal FP32 numbers.
- **Dot cancellation.** The first half of the keys have products `2^24, 1, −2^24` on columns (0, 4, 8) or (0, 1, 4), with all other products zero. These intentionally extreme FP16 inputs use magnitudes up to 4,096. Only one width loses the unit term on each layout. Lane zero then returns 0 where the reference gives 0.0441654. Either width can win depending on channel placement.

**Software experiment.** Compute an independent FP32 state for each 32-key block. Merge the states in order by taking the larger maximum and rescaling the lower block's denominator and numerators before adding. Keep the scores, LUT and arithmetic precision fixed. The final maximum error falls to 1.59e-6 on the 8,192-key rising case and 1.42e-5 on the 32,768-key tiny tail. All final components pass the mixed tolerance on those two cases. The 32,768-key rising case worsens slightly to 1.10e-6. Dot cancellation remains. Only final outputs were checked for this variant. A straightforward hardware implementation would hold a second 520-byte state per active head and require extra merge operations. No latency or area improvement is implied.

## What the test measures

The [existing PE testbench](rtl/tb_attention_pe.sv) runs one unmasked query against a stream of keys at head dimension 128. Both configurations use the pipelined exponential and overlap value updates. C4 has four dot and value lanes. C8 has eight. Each receives the same binary16 inputs. The testbench feeds the binary32 running maximum, denominator and 128 numerators back into the PE after each key. The reported output is numerator divided by denominator **in software using binary64**. The experiment covers one head and the softmax recurrence. It excludes a physical divider, memory system, end-to-end model and multi-query scheduling.

The [audit](rtl/check_long_accuracy.py) asks two separate questions.

1. **Is the RTL consistent with its arithmetic model?** For each prefix, compare the score and 130 state words bit for bit with an independent NumPy model. It rounds each FP32 lane accumulation, lane reduction and state operation separately. It reconstructs the exponential coefficients from their formula and reproduces the fixed-point rounding. This model targets the finite operands in these fixtures.
2. **How close is the result to dense attention?** Widen the same binary16 inputs to binary64, compute scaled scores, subtract one global maximum and exponentiate. A common scale cancels from the ratio for every prefix. All reference weights are checked for underflow. Cumulative weighted sums take linear work and space in stream length. The final point is cross-checked with a separate weighted matrix-vector product and `math.fsum` denominator.

As in [the short PE tests](rtl/check_pe.py), a normalized component passes when its absolute error is at most `5e-6 + 1e-5 * abs(reference)`. Each prefix fails if any component exceeds that limit. This is an engineering check, with no claim about task-level model quality. Adversarial inputs deliberately probe that tolerance. The audit records all misses and raises on discrepancies with the bit-level model.

## Replay

To reproduce the mix of RTL and software rows reported above, run these commands from the checkout root with NumPy and Icarus installed.

```powershell
python -B experimental/rtl/check_long_sim.py
python -B experimental/rtl/check_long_accuracy.py
```

For the local standalone Windows Icarus package, append `--windows-library ..\mqa-systolic-review\iverilog\Library` to the first command. The default uses two workers. Use `--jobs 1` for serial simulation. For a shorter run, append `--cases normal rising_max` to the simulator and `--rtl-cases normal rising_max` to the audit. All omitted cases then use software. The 32,768-key extensions always use software. The audit also accepts `--available` to read every complete trace pair in the output folder, including previous runs, and write files prefixed with `partial_`.

The simulator writes compressed arrays of every prefix's raw binary32 words and cycle count. The audit checks hashes of the fixture and RTL, then produces [summary statistics](../results/width/long/summary.csv), [selected prefix errors](../results/width/long/checkpoints.csv) and [all final vector components](../results/width/long/outputs.csv). The checkout ignores the results directory. Both scripts regenerate the files locally.
