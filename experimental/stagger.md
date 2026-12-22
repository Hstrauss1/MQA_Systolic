# Staggered final outputs on one port

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**A staggered drain can save clocks when enough columns finish early.** With eight columns, the four-query swap actually costs 328 clocks at four lanes and 152 at eight relative to ordinary pairing. With the larger 216- and 354-column configurations, an isolated RTL output controller saves 1,420 and 2,300 clocks respectively under the modeled completion pattern. Only the small cases run the complete arithmetic array. The large cases validate timing and ordering of the output port, assuming the specified PE completion times.

## What the RTL changes

[cached_stagger.v](rtl/cached_stagger.v) accepts exactly two full tiles, `N = 2C`. It shares the [ordinary pair](rtl/cached_pair.v) interface, per-head arithmetic, parity-interleaved 1RW relay SRAMs, and two-tile KV cache striped on token bit 1. It does not replicate query, key or value state for the permutation. It instantiates [stagger_drain.v](rtl/stagger_drain.v), a single ready/valid output controller. The tested full designs use H=1, D=128 and F=W. The first tile and its sequential query replacements proceed as before.

For column j, let x(j) exchange adjacent complete ranges of K descending assignments. A final incomplete pair remains in place. The second query becomes `2C−1−x(j)`. It starts at slot `j+2` and consumes every key through its own index in ascending order. It therefore finishes `j−x(j)` slots relative to synchronized completion. There are three possible release times, −K, 0 and +K. The permutation changes which query must arrive on each Q transfer. The source honors `q_index` and the sink receives tagged `out_index` rows.

The arithmetic PE stops at its final key. Its local state banks can then serve the output port. The separate K/V relay continues forwarding valid data to later columns, even after its own PE has retired. Injection stops after the final valid key. Later slots propagate the remaining beats from the relay banks. The original cache still has at most one request per bank group. Each relay uses opposite beat parity for read and write and stores K and V in separate address ranges. No dual-port SRAM, extra relay or replicated array is used for staggering.

The controller sorts columns by completion tier and then by ascending destination burst address, reversing query order within each burst. This matches [gap_wave.py](../analysis/gap_wave.py) for swaps divisible by four, including a partial tail. A tier release makes ready rows immediately eligible. One header and 32 numerator beats occupy the only output port per row. A stall holds the packet while the other PEs and their relays continue. No unbounded payload FIFO is assumed. The local state stays resident until extraction. A stalled W4, C8, K4 test held the first early result past the late release and completed in 3,982 clocks with the same state digest.

## Complete two-tile RTL

[Measured clocks](../results/cached/stagger_summary.csv) include filling the cache, loading queries, all arithmetic and delivery of the final beat. Each design uses identical data and beat widths within a row. Positive savings favor staggering.

| W | C | K | Rolling | Ordinary pair | Staggered | Saved vs pair |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 4 | 3,627 | 3,103 | 3,431 | −328 |
| 8 | 8 | 4 | 2,171 | 1,927 | 2,079 | −152 |
| 4 | 4 | 1 | 1,863 | 1,667 | 1,716 | −49 |
| 8 | 4 | 1 | 1,127 | 1,035 | 1,040 | −5 |
| 4 | 8 | 1 | 3,627 | 3,103 | 3,086 | 17 |
| 8 | 8 | 1 | 2,171 | 1,927 | 1,866 | 61 |

K=1 illustrates sensitivity to a smaller permutation. It requires single-row reorder access and is incompatible with the event model's four-row bursts. Four columns cannot fit two full four-query swap groups. The C4 rolling and pair measurements come from the [prior matched runs](../results/cached/paired.csv) after checking their full output digests.

Across 11 new commands, all 20,800 FP32 state words matched the ordered numerical model. The largest normalized absolute error against dense FP64 attention was 3.09×10⁻⁷. The testbench checks each active K and V beat, the causal mask, first-key handling, slot interval, input and output order, output hold behavior and elapsed clocks. The SRAM model invalidates unused outputs and checks requests. The audit compares row-sorted payload hashes across scheduling modes. See [four-lane runs](../results/cached/stagger_w4.csv) and [eight-lane runs](../results/cached/stagger_w8.csv).

## When one port helps

Let I be the arithmetic slot interval, D = KI the release displacement in clocks, Q = K floor(C/(2K)) the number of early rows and also the number of late rows, and R = C−2Q the unchanged rows. Take the ordinary pair's synchronized completion as time zero. With the output port always ready the completion times are

```text
early tier     = −D + 33Q
unchanged tier = max(0, early tier) + 33R
last result    = max(D, unchanged tier) + 33Q
saving         = 33C − last result
```

When R=0, a gain requires 33Q > D. The gain cannot exceed D. At C=8 and K=4, the first four rows take 132 clocks while the last four are delayed by 460 or 284 clocks. Pairing without the swap wins on both widths.

The [controller-only sweeps](../results/cached/stagger_drain.csv) drive the RTL controller with ideal tier release pulses. They check every physical index, row tag, clock of header acceptance and packet length. They omit arithmetic, wires and external memory. The [separate DMA model](../results/cached/stagger_dma.csv) uses a final output offset of C mod 8 and includes external service and buffering. The audit verifies all seven DMA-compatible permutations against the schedule's own exchange function.

| C | W | K | Normal port clocks | Staggered port clocks | Port saving | Modeled saving with DMA |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 4 | 264 | 416 | −152 | −144 |
| 16 | 8 | 4 | 528 | 548 | −20 | −36 |
| 24 | 8 | 4 | 792 | 680 | 112 | 96 |
| 32 | 4 | 4 | 1,056 | 988 | 68 | 52 |
| 216 | 8 | 20 | 7,128 | 5,708 | 1,420 | 1,420 |
| 354 | 4 | 20 | 11,682 | 9,382 | 2,300 | 2,268 |

These are final-drain clocks relative to the same synchronized completion, excluding ordinary work before the drain. The large-array results are conditional on the assumed launch intervals and ready releases. They do not measure end-to-end throughput, routed clock rate, SRAM access timing at scale or integration with the variable-length [multi-pair top](rtl/cached_many.v). A real host must also deliver permuted queries and place the tagged output bursts.

## Reproduction

Run from the repository root after producing [the matched two-tile baseline](cached.md). The two simulation scripts accept `--windows-library ../mqa-systolic-review/iverilog/Library` with the Windows Icarus bundle.

```powershell
python -B experimental/rtl/check_stagger.py
python -B experimental/rtl/check_stagger_drain.py
python -B experimental/rtl/check_stagger_audit.py
```

The full-array script also accepts `--lanes 4` or `--lanes 8` to run each width independently. The audit expects both output files.
