# Does banked stationary KV close the original latency gap?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**The area saving is real but diluted by sharing.** One KV store serves all 32 heads in a column. The original fixed-depth schedule still pays for every fill, drain and external state spill. The storage change alone cannot match the optimized rolling or dual-broadcast schedules on either Azure trace under the stated budget.

## Accounting for sharing

The small [register mapping](../results/asic/linked_map.json) and [banked mapping](../results/asic/banked_map.json) each use four lanes, one head and two columns. Mapped logic plus macro area falls from 168,075.368 to 110,848.584 µm². The [RTL](../results/asic/banked_array.v) creates the KV store outside the head loop. The comparison therefore attributes (168,075.368 − 110,848.584)/2 = 28,613.392 µm² of savings to each shared store, once per column. Flattening also changes the surrounding logic, so this is an incremental estimate.

| Quantity in µm² | Four lanes | Eight lanes |
|---|---:|---:|
| Original register KV per column | 34,783.756 | 34,352.304 |
| Banked KV per column | 6,170.364 | 12,340.728 |
| Buffered linked PE per head | 54,351.324 | 90,909.680 |
| Original interior column at H32 | 1,774,026.124 | 2,943,462.064 |
| Banked interior column at H32 | 1,745,412.732 | 2,921,450.488 |
| Reduction at H32 | 1.61% | 0.75% |

The [synchronous store](rtl/stationary_kv_sram.v) uses two 32×64 macros at four lanes and four at eight. Eight-lane area assumes twice the four-lane banked cost. Only the four-lane two-column difference was measured. Both widths have [small RTL checks](../results/asic/banked_checks.csv). A start handshake primes the synchronous read path. The model gives no latency reduction at fixed width and column count.

For C columns and H heads, linked cell area is H × (edge + (C−1) × buffered PE) + C × KV. Edge costs are 44,640.918 and 74,968.908 µm². With the same 580 mm² budget and 1% control allowance, the column counts change as follows.

| Heads sharing one KV | C4 registers | C4 banks | C8 registers | C8 banks |
|---:|---:|---:|---:|---:|
| 1 | 6,442 | 9,487 | 4,584 | 5,561 |
| 4 | 2,277 | 2,568 | 1,442 | 1,527 |
| 8 | 1,222 | 1,302 | 754 | 776 |
| 16 | 635 | 655 | 385 | 391 |
| 32 | 323 | 329 | 195 | 196 |

These are integer cell-area limits, including a common steering reserve. Scratch, wiring, clock tree and physical whitespace are outside the budget. Only the H32 cases are timed. [All geometry assumptions](../results/gap/banked_area.csv)

## Matched projection

We reuse the [Azure frequency table](real-workloads.md), 28,185 requests over 4,119 exact lengths. The [linked event model](../analysis/experiment_linked.py) uses the original spill schedule, serialized KV installation, 512 B/cycle aggregate DRAM, 8 MiB scratch, 16 banks, 512 B/cycle per local direction, 115 or 71 clocks per update, and a 5 ns clock. The comparison uses the [mapped cached PE](../results/asic/unit/area.csv) cost and the same banked KV unit cost for two staging stores per stream. This buys 356 / 217 query positions for one stream and 356 / 216 for two. Blocking uses the [original schedule](../analysis/real_attention.py), while rolling and dual use [causal diagonal retirement](gap.md).

The earlier 5.6% gap used different area proxies and no common control reserve. Repricing both designs changes the size of that gap. The historical register timings in the CSV are labeled separately. Direct register-to-bank timing comparisons use nine empirical quantiles per service and width at the same 1% reserve.

| Modeled schedule | Columns | Code, ms | Conversation, ms | Pooled, ms |
|---|---:|---:|---:|---:|
| Banked linked C4 | 329 | 9.4246 | 3.5971 | 5.4205 |
| Banked linked C8 | 196 | 12.1809 | 4.0236 | 6.5760 |
| Blocking cached C4 | 356 | 8.5672 | 3.2184 | 4.8920 |
| Blocking cached C8 | 217 | 8.4309 | 3.1131 | 4.7770 |
| Rolling cached C4 | 356 | 7.2249 | 2.4907 | 3.9720 |
| Rolling cached C8 | 217 | 7.0559 | 2.3597 | 3.8291 |
| Dual broadcast C4 | 356 | 6.9626 | 2.3549 | 3.7967 |
| Dual broadcast C8 | 216 | 6.9263 | 2.2855 | 3.7376 |

Banked C4 takes **13.47% longer** than the fastest repriced blocking cached design on the pooled distribution. It would need an additional 11.87% latency reduction to tie. Neither banked width beats its corresponding rolling schedule on any request. Holding the old cached estimate at 5.1369 ms for historical context would leave a 5.52% overhead. That comparison mixes cost assumptions, so the matched table is the stronger evidence. [Weighted results](../results/gap/banked_summary.csv) · [Individual lengths](../results/gap/banked_lengths.csv)

At the [36 matched quantile points](../results/gap/banked_paired_samples.csv), banked C4 wins 12 of 18, reducing summed cycles by 1.54%. C8 wins 13 of 18, reducing summed cycles by 2.55%. Samples include each trace maximum and receive equal counts here. These percentages describe only the diagnostic points. An extra column can slow a short prompt when the number of passes stays constant but a longer chain still drains.

## Optimistic ceiling for the original schedule

Give linked zero-area KV, retain the original fill rule and scan every integer width that fits. For length T, P = ceil(T/C), the packet count is T×P − C×P×(P−1)/2. The array needs at least (packets + (C−1)×P) × interval clocks. Add one launch and cold KV response per pass, one external data clock per key and the serialized 128/W installation clocks per key. The bound also enforces compulsory traffic at peak bandwidth. It ignores row penalties, turns, most latencies and queue stalls. It applies to this schedule only.

| Pooled bound | C4 | C8 |
|---|---:|---:|
| Maximum columns with free KV | 330 | 197 |
| Best possible mean under the bound | 5.3383 ms | 4.7934 ms |
| Minimum columns to reach 4.7770 ms blocked cached | 390 | 198 |
| Minimum columns to reach 3.8291 ms rolling cached | 567 | 264 |
| Minimum columns to reach 3.7376 ms dual broadcast | 591 | 273 |

These thresholds are necessary, with no guarantee of sufficiency. The narrowest pooled blocked gap under this relaxation is only 0.0164 ms. On conversation alone, the eight-lane bound leaves open a possible win over blocking. The event replay includes the costs omitted by the bound. [Per-trace bounds](../results/gap/banked_limits.csv)

## Reproduce

Generate the ASIC maps, linked per-component estimates, SRAM and cached PE tables, and Azure inputs first. Run at the repository root.

```powershell
python -B analysis/gap_banked.py --jobs 2
python -B analysis/gap_banked_results.py --samples
python -B analysis/gap_banked_results.py
python -B analysis/gap_banked_checks.py
```

The optional `python -B analysis/gap_banked.py --kind dff` generates the full same-reserve register control for inclusion when rerunning the analysis. Generated outputs stay under `results/gap/banked*`.
