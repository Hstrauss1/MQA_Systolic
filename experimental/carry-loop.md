# KV-stationary attention with local feedback

For **one 128-dimensional head, two physical columns, four lanes and eight causal tokens**, the default `REFILL=0` wrapper completes in **3,016 clocks** with ready inputs and output. This matches the software-managed reference. The hardware supplies the same prefixes at PE0 using 19 additional single-port SRAM macros. There is no latency improvement against the reference at this bandwidth. The result establishes that a finite store and concrete feedback controller sustain its schedule on this small tile.

## Operation

`rtl/carry_loop.v` accepts one command with 1–8 rows. It instantiates the existing banked linked array. The controller loads a pair of KV rows, then streams the active query suffix through PE0 followed by PE1. It sends one empty slot to drain PE1 before loading the next pair into the same physical columns. A single leftover KV row uses PE0 and masks PE1. The mask passes the state unchanged. Reset aborts a command. Each pass's query order is increasing.

A query enters from outside once. During pass 1, queries 2 through 7 are also written locally as the dot-product pipeline consumes them. On later passes, PE0 reads the original FP16 query and the previous FP32 maximum, denominator and 128-element unnormalized numerator. Every completed row leaves once. Every unfinished row returns only to local SRAM. The controller never merges independently computed partial attention results.

| Pass | Resident KV | Queries injected | States restored | States saved | Load clocks | Array clocks | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 0, 1 | 8 | 0 | 6 | 64 | 1,035 | 1,099 |
| 2 | 2, 3 | 6 | 6 | 4 | 64 | 805 | 869 |
| 3 | 4, 5 | 4 | 4 | 2 | 64 | 575 | 639 |
| 4 | 6, 7 | 2 | 2 | 0 | 64 | 345 | 409 |
| Total | | 20 | 12 | 12 | 256 | 2,760 | 3,016 |

For n tokens the no-stall cost is 32n load clocks plus 115 clocks for each slot. Pass b, with zero-based first KV token b, takes n−b+1 slots including its drain. This counts all masked columns and fill/drain time. The eight-token run has 36 useful key evaluations in 24 two-column slots, or 75% utilization by that measure.

## Capacity and ports

Each `fakeram45_32x64` instance has a synchronous 64-bit 1RW port and 256 bytes. The original tile has four KV macros plus three link-payload macros. Local feedback adds the following banks.

| Feedback data | Macros | Allocated bytes | Peak live bytes | Read bytes per run | Write bytes per run |
|---|---:|---:|---:|---:|---:|
| FP16 Q | 6 | 1,536 | 1,536 | 3,072 | 1,536 |
| FP32 numerator | 12 | 3,072 | 3,072 | 6,144 | 6,144 |
| FP32 maximum and denominator | 1 | 256 | 48 | 96 | 96 |
| Total | 19 | 4,864 | 4,656 | 9,312 | 7,776 |

The totals for the complete wrapper are 26 macros and 6,656 allocated SRAM bytes, excluding registers and logic. The peak live *state alone* is 3,120 bytes. The rest of the live feedback footprint is retained Q. The testbench counts enabled macro ports and observes a peak of 16 bytes per clock in each direction, measured separately.

Each retained query has a Q bank and two U banks. During replay the incoming query and outgoing query occupy different rows. The first Q beat is prefetched at launch. The next Q beat is read while the current beat is consumed. The last Q beat initiates the first U read. Subsequent U reads occur when the previous beat is accepted, with a capture register accommodating the two-clock value cadence. The first metadata word is prefetched during the last KV load. Later metadata reads coincide with launches and writes occur on commits. The SRAM model poisons inactive and written outputs. The checks monitor conflicts and stale reads.

The external KV interface accepts 32 paired 64-bit K and V beats per row. The separate Q port accepts 32 64-bit beats per row. The result port returns 32 128-bit U beats followed by one `out_last` trailer with M at bits 63:32 and L at bits 31:0. The receiver normalizes the output. The eight-token transaction transfers 4,096 KV bytes, 2,048 Q bytes and 4,160 useful result bytes. The unused top half of the trailer occupies another 64 bytes across eight rows. There is no off-chip feedback traffic in this configuration.

## Verification

`rtl/check_carry_loop.py` generates the standard banked top in a temporary directory and compiles two Icarus tests. The unchanged reference bench logic stores its feedback in testbench arrays. The new bench drives only the command, KV, first-pass Q and final output handshake. Hierarchical probes observe the feedback path without supplying its contents.

For the two SantaCoder activation fixtures, head 0 at positions 2040–2047 forms an isolated eight-token causal window. Both fixtures produced bit-identical values for **all 20 committed prefixes** relative to the software-managed bench. Each of the 12 restored states matched its preceding save, and every Q beat at PE0 matched the original FP16 query. Each final output stream was checked independently of the internal commit trace. Maximum absolute normalized error over every prefix versus FP64 was 5.09×10⁻⁹ for baseline and 5.12×10⁻⁹ for reuse. These labels identify the input tensors.

With fixed-seed input gaps, suppressed output handshakes and a sustained stall, both eight-token fixtures took **3,399 clocks**. The additional 383 clocks comprise 93 KV waits, 77 Q waits and 213 output waits. A preliminary run with different contents is reset partway through an unfinished U write. The reported timing begins after the scored command is accepted and excludes the aborted run. The seven-token stress case issues back-to-back commands without resetting the SRAM. The suite covers every supported length, masked tails, tied logits, a late maximum and rejection of lengths 0 and 9.

Run from the repository root after preparing the two NPZ activation fixtures under `results/activations/source`. Append `--windows-library ../mqa-systolic-review/iverilog/Library` with the portable Windows package.

```powershell
python -B experimental/rtl/check_carry_loop.py
```

Results are under `results/stationary/`. The file `loop_checks.csv` reports per-command timings, traffic, numerical error and output hashes. The files `loop_passes.csv` and `loop_states.csv` record pass boundaries and per-prefix hashes. If `prefixes.csv` is present the checker additionally compares against those saved reference digests. Hashes cover M, L and U as little-endian FP32 values in query order.

This is a fixed-capacity protocol demonstration. The local store has no spill path. Larger sequences would require more memory or an explicit backing-store protocol. The RTL simulation does not establish a clock frequency, mapped energy, area, or an advantage over another schedule. The numbers here apply only to serialized KV loading with `REFILL=0`.
