# How much does it cost to reuse a column?

The original multi-head design can save columns with a small **single-token decode** penalty at long context. **Causal prefill** behaves differently. Its unfinished queries must cross the reused columns again. The test also reveals a storage problem in long rows and a way to remove the score queues without changing outputs or completion time.

The results here compare versions of the same array. They establish no advantage over a modern GPU or an equal-power fused accelerator.

## 1. What ran

```text
                   K0,V0          K1,V1             Klast,Vlast
                     ↓              ↓                     ↓
  head h       [lower MAC] ─Q→ [lower MAC] ─Q→ ... [lower MAC]
                     ↑ score        ↑ score               ↑ score
  saved state → [upper V0] ───→ [upper V1] ───→ ... [upper Vlast] → O/l
        ↑                                                  │
        └────────── save unfinished (m,l,O) by head and query┘
  head h+1           ↓              ↓                     ↓
                  same KV, independent Q and running state
```

[Report](report/report.tex) · [Head layout](documentation/resources/mqa-designs/MultiHeaded.png) · [Feedback](documentation/resources/mqa-designs/ReuseModel.png) · [RTL](experimental/rtl/kv64_array.sv) · [Checker](experimental/rtl/check_kv64.py)

The main instance has four heads, sixteen columns, two passes, 128 elements per vector and four serial MAC lanes at each head-column intersection. Each pass installs one KV pair per column through the north edge. KV propagates down head rows and stays in place. The upper state moves right and is normalized only after the last applicable pass. A causal row skips entirely finished passes. The diagonal block still computes masked dots and forwards state unchanged for those keys.

Both Q paths passed nine runs each. Per path the checker compared **131,584 output words and 25,728 full state updates** bit for bit with a separate serial FP64 recurrence. It checked the dot results, saved states, ordering, lane spacing, one KV load across heads, causal masking, ties, extreme jumps, distinct heads, pauses, restart, dense attention and decode. The random causal case had 960 masked updates and 64 restores. The maximum absolute error against a second, differently ordered dense NumPy calculation was 1.78e-15 across the suite.

This is a clocked functional implementation with behavioral binary64 multiplication, addition and division. The dot is unscaled and multiply and add round separately. The reference uses 85-digit Decimal exponentiation rounded to binary64. The simulator uses a separate range-reduced fixed-point implementation, also checked on 5,495 exponential inputs. Bit equality is specific to the tested inputs and operation order. The seven-clock full-vector update, carry access and output bandwidth are modeled. They have no FP64 physical timing guarantee.

[Original regression](results/kv_stationary/verification.csv) · [Delayed Q regression](results/kv_stationary/aligned.csv) · [Exponential test](experimental/rtl/check_kv64_exp.py)

## 2. What the 14 clocks mean

Each row holds the same 32 logical tokens and four heads. Numbers are enabled clocks in simulation from the first KV beat through the last valid result. All three mappings produced identical output bits within each workload.

| Columns | Passes | Decode | Causal prefill | Dense prefill |
|---:|---:|---:|---:|---:|
| 32 | 1 | 484 | 1,476 | 1,476 |
| 16 | 2 | 744 | 2,216 | 2,728 |
| 8 | 4 | 1,264 | 3,696 | 5,232 |

For causal prefill with two passes, the last old Q launched at tick 1,120. Its state left the final head at 1,363. The new KV load covered ticks 1,364–1,491. Q restarted at 1,492 and the first upper PE consumed the restored state at 1,620. This gives **128 idle clocks before Q, 256 before the upper update**, and 340 clocks beyond the usual 32-clock launch interval. These intervals overlap and must never be added together. The local carry read was ready when the score arrived, exposing zero additional clocks.

The [original model](analysis/kv_reuse_model.py) adds 14 cycles per boundary for two exponentials and vector arithmetic. Continuing from an existing state requires no independent softmax merge in this implementation. Replacing 14 with 256 while also charging installation and dot fill would double count work.

For a pass with q active queries per head, the [measured controller model](analysis/kv64_projection.py) is

```text
128 install + (q - 1) × 32 issue + 128 dot + (H - 1) skew + C × 7 state + 1 tail
```

The equation matches all nine measured totals. The original code instead uses the packet interval for the column traversal, including 128 clocks per column for one decode packet. The two models can agree on relative penalties while producing very different absolute totals.

[Cycle evidence](results/kv_stationary/timing.csv) · [Boundary timestamps](results/kv_stationary/boundaries.csv)

### Extrapolation to 8,192 tokens, 64 heads

Each multiplier is relative to that column's own one-pass estimate. The two ideal columns use the measured recurrence. The bandwidth columns charge FP16 Q, KV and final output, with FP32 carry. Installation is serialized and execution overlaps perfectly with stream service inside each pass. These bandwidth floors are optimistic models. A 1 MiB carry budget spills the excess in both directions. It excludes the separate memory needed for KV, score buffers and other logic.

| Passes | Original decode model | Ideal decode | Ideal causal | Causal at 512 B/clock, all carry local | Same, 1 MiB carry |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.000× | 1.000× | 1.000× | 1.000× | 1.000× |
| 2 | 1.008× | 1.006× | 1.411× | 1.246× | 2.239× |
| 4 | 1.023× | 1.017× | 2.232× | 1.738× | 4.716× |
| 8 | 1.054× | 1.039× | 3.876× | 2.723× | 9.670× |
| 16 | 1.116× | 1.083× | 7.162× | 4.692× | 19.579× |

At 16 passes, decode needs only 32.5 KiB of carry, while causal prefill needs 243.75 MiB at peak. Reusing columns divides the installed KV capacity by P. It does not divide total SRAM or total silicon by P. These decode comparisons start cold. A one-pass machine that can keep KV hot across successive tokens has a further advantage.

[Projection sweep](results/kv_stationary/projection.csv)

### The waiting scores

In the original implementation, the dot arrives at column j after j hops. Its state arrives after 7j clocks. At a 32-clock query interval a separate queue there needs at least `min(q, ceil(6j/32))` slots, allowing simultaneous read and write. The sum grows quadratically with width for long prefill. The functional model uses conservative uniform rings. The estimates below give the original path credit for minimum queue sizes.

The alternative delays each Q hop to seven clocks. Score and state meet on the same edge and the PE checks their query IDs before consuming them. Launch spacing, pass order and per-head outputs stay unchanged. For the FP16/FP32 projection each Q link carries four 16-bit elements and four sets of 33 control bits. The table charges that metadata on both paths and charges the original queue only 32 bits per score, omitting its tags.

| Columns | Original link and queue bits divided by delayed link bits, long prefill |
|---:|---:|
| 16 | 0.19× |
| 256 | 0.71× |
| 512 | 1.27× |
| 2,048 | 4.63× |
| 8,192 | 18.07× |

This improvement applies to wide prefill arrays. Short rows and isolated decode favor the short Q hop. Registers and SRAM have different area and energy costs. A storage ratio cannot establish a silicon speedup. [Capacity audit](results/kv_stationary/alignment.csv)

## Reproduction

Run at repository root with Python, NumPy and Icarus Verilog. The Windows standalone compiler takes an additional `--windows-library PATH` on each simulator command.

```sh
python experimental/rtl/check_kv64_exp.py
python experimental/rtl/check_kv64.py
python experimental/rtl/check_kv64.py --aligned
python experimental/rtl/check_kv64_timing.py
python analysis/kv64_projection.py
python analysis/kv64_alignment.py
```
