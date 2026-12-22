# Can the array beat cached MQA prefill?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The original linked schedule pays repeated fill, drain and spill costs. Keeping the packets in a ring eliminates intermediate external traffic, but still leaves the last group underused. Moving to stationary queries changes the outcome. Each PE can return a query as soon as it reaches the causal diagonal, freeing that position for another query. A paired schedule sends the second key sequence down neighbor links while later columns finish the first sequence.

This is a new scheduling experiment. The results below are **modeled attention-layer latency**, using the [public Azure trace protocol](real-workloads.md) on all 28,185 requests and 4,119 distinct context lengths. Means are weighted by request count. The pooled average weights 8,819 code and 19,366 conversation requests. Each job starts cold. No timing or area result below establishes a routed chip.

## Main result with mapped query-resident PEs

**The paired wave beats the optimized single broadcast on both traces. It effectively ties two independent broadcasts.** The paired and dual designs can reverse order with a difference of one column. This study supports testing both implementations. It cannot establish a throughput advantage over all tiled attention designs.

| Schedule | Columns | Code, ms | Conversation, ms | Pooled, ms |
|---|---:|---:|---:|---:|
| C4 single broadcast | 356 | 7.22485 | 2.49071 | 3.97201 |
| C4 dual broadcast | 356 | 6.96261 | 2.35494 | 3.79667 |
| C4 paired | 354 | 6.90297 | 2.35043 | 3.77491 |
| C4 paired, staggered final outputs | 354 | 6.89290 | 2.34197 | 3.76594 |
| C8 single broadcast | 217 | 7.05588 | 2.35970 | 3.82912 |
| C8 dual broadcast | 216 | 6.92630 | 2.28553 | 3.73761 |
| C8 paired | 216 | 6.91892 | 2.28381 | 3.73412 |
| C8 paired, staggered final outputs | 216 | 6.91206 | 2.27837 | 3.72824 |

The eight-lane design with staggered final outputs saves **2.04% on code, 3.45% on conversation and 2.63% pooled** against the fastest single broadcast. Against dual broadcast it saves 0.21%, 0.31% and 0.25%, winning on 17,946 of the 28,185 requests. A faster heuristic or less conservative arbitration could readily erase these differences. The optimistic dual arithmetic limits are 6.83343 and 2.21238 ms. [Per-length records](../results/gap/mapped_lengths.csv) · [Weighted summaries](../results/gap/mapped_area.csv)

The [mapped cached PEs](../results/asic/unit/area.csv) occupy 50,363.186 and 82,604.628 µm² per head at C4 and C8. With four positions and 32 heads, the [C4 control and SRAM measurements](../results/asic/overlay.csv) give (84,175.814 − 65,200.818) / 3 = 6,324.999 µm² of incremental area per link. The [C8 mapping](../results/asic/overlay8.csv) gives (103,284.608 − 65,966.632) / 3 = 12,439.325 µm². Each link is shared by all heads. The sensitivity model charges one link per column, including an extra staging relay for alternating bank parity. It also charges two KV source buffers for single broadcast and four for both two-stream designs. This is conservative because the small overlay difference already includes source-selection changes. Control and routing costs at larger scales remain uncertain.

Each design reserves 5.8 mm² of the same 580 mm² for steering and control. This illustrative 1% allowance exceeds the simple replication of the measured four-position C4 rolling control logic, 28,781.732 µm² per four positions or about 2.56 mm² for 356 positions. SRAM scratch, off-chip interfaces, routing, clock network and physical whitespace remain outside the budget. The zero to five percent sweep below tests that unverified area allowance. The clock is held constant across designs.

### How much overhead changes the ranking?

| Common control reserve | C8 paired / dual columns | Paired advantage on code | Conversation | Pooled |
|---|---:|---:|---:|---:|
| 0% | 218 / 218 | +0.203% | +0.272% | +0.232% |
| 0.5% | 217 / 218 | −0.259% | −0.178% | −0.225% |
| 1% | 216 / 216 | +0.206% | +0.313% | +0.251% |
| 2% | 213 / 214 | −0.281% | −0.321% | −0.298% |
| 5% | 207 / 208 | −0.292% | −0.317% | −0.303% |

Percentages measure the time saved by the staggered final schedule against dual broadcast. At the 1% allowance, an extra **285 / 250 / 266 clocks per query block** on code, conversation and the pooled distribution would remove the lead. The corresponding exposed cost per active key step is 0.151 / 0.238 / 0.187 clocks. Slowing only the paired clock from 5.000 ns to 5.013 ns would erase its pooled advantage under proportional scaling. With one fewer paired column at the same clock, pooled time rises to 3.74657 ms, behind dual's 3.73761 ms. [Full sensitivity](../results/gap/sensitivity.csv)

## What changed

The array still has 32 query heads sharing a single KV head, causal masking, width 128, FP16 input and output, and FP32 online state. The nominal clock is 5 ns. The measured active key intervals are 115 clocks at four lanes and 71 at eight. Scratch capacity is 8 MiB at 256 B/cycle. All designs have one aggregate 512 B/cycle DRAM channel, 512 B/cycle local ports in each direction, four-query DMA batches and two FIFO slots per direction. Final division is excluded consistently.

| Stage | Code C4 | Conversation C4 | Code C8 | Conversation C8 |
|---|---:|---:|---:|---:|
| Linked with external spills | 9.461 | 3.611 | 12.376 | 4.075 |
| Circulating groups | 8.459 | 3.159 | 8.091 | 2.792 |
| Cached, blocking transfers | 9.150 | 3.405 | 9.109 | 3.328 |
| Cached, diagonal release and reallocated area | 7.672 | 2.631 | 7.653 | 2.547 |
| Paired using register relays | 7.559 | 2.562 | 7.674 | 2.540 |
| Paired with query staging | 7.459 | 2.516 | 7.560 | 2.486 |

Values are mean milliseconds per request. These first rows use the earlier [SRAM-backed linked PE area](../results/sram/area.csv) as a proxy. The original linked and blocking rows retain the previous 327/197-column configurations. The new register-relay and ring rows fit 326/197 fully buffered positions. A broadcast-only design gets the area back from surplus KV stores and fits 333/199 positions. See [area accounting](../results/gap/areas.csv), [jobs by length](../results/gap/lengths.csv) and [aggregates](../results/gap/summary.csv).

**Ring.** Load all KV once. Rotate a group of C queries through a loop of C buffered columns for each required causal pass. When the old key's V beat is consumed for the last time, replace that address with the new key and value, one column per slot. The ring needs a feedback path, buffered edge and masked padding for the final group. For G = ceil(T/C) groups and final group size b, the slot count is C·G(G+1)/2 − (C−b) + C−1. A single fill and drain suffices. Under the proxy C4 geometry, the ring brings the mean external traffic down from 419.80 to 34.60 MB on code and from 118.79 to 19.51 MB on conversation. All the improved cached alternatives also reach these traffic counts.

**One broadcast.** Keep Q and running state local. Divide queries into full blocks with the shortest block first. In a block ending at exclusive index h, all columns consume the same stream of h keys. Column j finishes early enough to read its output and load another query while other columns keep computing. A 33-clock state extraction and 32- or 16-clock query load fit in one key interval. A fictitious zero-overhead time for this particular lockstep schedule is the sum of the block endpoints times the interval. This formula does not bound arbitrary fused attention.

**Two broadcasts.** Split into two equal groups with one independent KV stream per group. Assign neighboring query blocks to opposite groups, choosing their ordering to keep the diagonal transfer windows about one block apart. Align only the two final full diagonals. This competing schedule uses the same four KV staging stores as pairing, reclaims all neighbor-link area, and serializes access to the shared DMA. The final drain can emit two rows per slot because 2 × 33 clocks fits both widths. The [dual simulator](../analysis/gap_dual.py) charges its two two-row writes using the shared DRAM. It also reports an optimistic arithmetic bound using perfect work balancing within this fixed block family and zero IO cost. Assignment is heuristic, leaving room for a better scheduler.

## How the pair works

For C = 4 and T = 8, the first four queries enter columns in ascending order. Turnover returns the old result and installs a replacement query. Each cell below is query index / key index.

| Slot | Column 0 | Column 1 | Column 2 | Column 3 |
|---:|---|---|---|---|
| 0 | 0 / 0 | 1 / 0 | 2 / 0 | 3 / 0 |
| 1 | Turnover | 1 / 1 | 2 / 1 | 3 / 1 |
| 2 | 7 / 0 | Turnover | 2 / 2 | 3 / 2 |
| 3 | 7 / 1 | 6 / 0 | Turnover | 3 / 3 |
| 4 | 7 / 2 | 6 / 1 | 5 / 0 | Turnover |
| 5 | 7 / 3 | 6 / 2 | 5 / 1 | 4 / 0 |
| 6 | 7 / 4 | 6 / 3 | 5 / 2 | 4 / 1 |
| 7 | 7 / 5 | 6 / 4 | 5 / 3 | 4 / 2 |
| 8 | 7 / 6 | 6 / 5 | 5 / 4 | 4 / 3 |
| 9 | 7 / 7 | 6 / 6 | 5 / 5 | 4 / 4 |

For consecutive blocks [a,b) and [b,h), the first query in column j needs a+j+1 keys. It turns over in the next slot. The second query h−1−j starts at slot a+2+j and requires h−j keys. A one-hop delay per column therefore makes all second queries finish together at boundary a+h+2. Two independent rectangular blocks on one broadcast stream require b+h slots before IO. Pairing saves b−a−2 slots. For an odd number of blocks, the initial short block runs alone. A partial first block can preload queries for unused positions.

The [two-tile RTL](rtl/cached_pair.v) exercises exactly two full blocks. Its special bank choice for streams separated by two keys requires a different approach for arbitrary offsets. The [multi-pair implementation](rtl/cached_many.v) stages one stream when the two reads would otherwise contend for a bank. Output permutation, large-array wiring and DMA timing have yet to be validated together. The plain paired column in the data omits the simulated final permutation.

## Memory timing and output order

The [event model](../analysis/gap_wave.py) reserves FCFS transfers with 64-byte bursts, 64 KiB rows, 24 clocks per row open, eight per turn and 40 return clocks. Each time window pays a closed first row and an eight-clock turn allowance. Four query rows need at most 112 data and row clocks. Two opposite-direction transfers plus two turns and a pipelined return therefore need at most 280 clocks. Even the faster PE allows 284 clocks over four rows. The simulator waits for the next input and the previous output batch before proceeding, charging extra waits on short tails.

1. During a paired transition, at most two source stores need filling. Two 128/W-beat fills fit in one key interval. Each link buffers one KV for the next column. Arithmetic order within a query is unchanged.
2. The final C slots of the reverse sequence need only one source. Prefetch one future 8 KiB query per slot into the scratch space remaining after KV, including a 72-clock lead for the first burst. The model checks each row's release, reserves the first 128/W clocks for KV, then writes the next 32 clocks into scratch. If capacity is insufficient, the schedule falls back to direct DMA.
3. At the synchronized boundary, extract output from one column while filling the previous column from scratch. Charge a final 32 clocks to complete the last query load. No old and new state operations overlap on the same column.
4. In the optional last-pair variant, swap adjacent groups of 20 assignments within the descending query order. This advances one set of completions by 20 slots and delays another by 20 slots. A partial remainder keeps its original order. Drain ready columns in four-row transfers while the relays continue to advance through retired positions. Apply this only to a final pair of full blocks. This permutation requires separate relay and arithmetic enables.

The design has to sustain direct query and output DMA, masked per-column start, local state feedback, simultaneous readout and compute in different columns, and the new broadcast or relay paths. The original blocking arrays provide a reference for timing changes. They do not implement the entire schedule.

## Reproduction

Generate the [Azure workload inputs](real-workloads.md#reproduction), connected KV estimates, [cached PE area table](../results/asic/unit/area.csv) and the small [paired RTL results](../results/cached/paired.csv). Run these commands at the project root with assertions enabled.

```powershell
python -B analysis/gap_experiment.py
python -B analysis/gap_dual.py
python -B analysis/gap_area.py
python -B analysis/gap_area.py --sensitivity
python -B analysis/check_gap.py
```

The [area sweep](../analysis/gap_area.py) also accepts explicit `--pe4`, `--pe8`, `--relay4`, `--relay8` and `--control` in µm² with a distinct output `--label`. Its default run uses the older proxy for comparison. The sensitivity run reads the actual per-head mapped estimates. The [checks](../analysis/check_gap.py) verify individual key ordering, causal coverage, readout timing, ring reuse, dual resource exclusions, request frequencies and weighted means. With the small paired RTL table present they compare compute intervals and slots for both rolling and paired cases. These comparisons exclude the full-scale IO and extrapolated physical costs.
