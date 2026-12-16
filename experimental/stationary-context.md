# Multi-pass KV-stationary attention

**The array can resume an unfinished query correctly after a KV reload.** This note examines the earlier linked datapath, where the testbench runs the outer loop. Subsequent designs implement a [one-head SRAM controller](carry-loop.md) and a [two-head MAC mesh with separate VPUs](../STATIONARY_ATTENTION.md). The cost of replay at scale remains open.

## What crosses a pass boundary

In [linked_array.v](rtl/linked_array.v), each of C physical columns holds one key and value shared by the query-head rows. PE0 takes Q, the running maximum m, the rescaled exponential sum ℓ and the unnormalized weighted-value vector u. Each live [PE](rtl/linked_pe.v) advances this recurrence by one key or forwards a masked state. A later pass starts from the saved tuple. There is no independent partial result to merge.

The [driver](rtl/tb_linked_array.sv) drains the columns, loads the next disjoint KV block into the same stores, then reads the original Q and returned state for each unfinished row. The testbench arrays serving Q and storing m, ℓ and u sit outside the mapped top. This experiment covers causal prefill. Replaying a query across physical tiles still visits each valid key once for that query.

For N tokens let P = ⌈N/C⌉. The array accepts **S = PN − CP(P−1)/2** query visits per head, including **S − N** continuations. The tested controller also schedules P(C−1) drain slots. With d = 128, a continuation reads 256 B of FP16 Q and 520 B of FP32 state. Including the preceding 520 B state write gives **1,296 B per head per boundary** at the array interface. This is logical traffic. Local storage and bypassing determine how much reaches external memory.

For N = 8, C = 2 and one head, the four passes accept 8, 6, 4 and 2 queries. The 12 continuations account for 15,552 B versus 4,096 B to fill all KV blocks. The [unstalled four-lane SRAM run](../results/asic/banked_checks.csv) takes 24 × 115 + 256 = **3,016 clocks**, including KV loads. It performs 36 useful updates in 48 available PE slots. Initial Q, final output, padding and bus protocol are outside the continuation byte count.

## What the hardware evidence establishes

The [SRAM variant](asic/banked.py) replaces the column KV registers with [synchronous memories](rtl/stationary_kv_sram.v). The [stationary test](asic/check_stationary.py) and [per-pass FP64 checker](rtl/check_linked.py) cover 36 cases, including two-head sharing, narrow ports, stalls and partial final blocks. The largest normalized absolute error was 3.29 × 10⁻⁷ or less on these short tests.

The [native OpenROAD runs](native-results.md) used Nangate45, a 6 ns clock and the same 840 µm square core for one head, two columns and four lanes. Both reached extracted routing with zero reported detailed-router violations.

| KV storage | Routed cell area, µm² | Setup slack, ns | Hold slack, ps |
|---|---:|---:|---:|
| [Registers](../results/cluster/native_49860101503.csv) | 207,058 | +1.0675 | −20.9 |
| [Synchronous SRAM](../results/cluster/native_49861139111.csv) | 142,646 | +1.1783 | −28.0 |

SRAM reduced reported cell area by 31.1% within the fixed footprint. **Both runs failed hold timing.** The [endpoint audit](../results/cluster/native_endpoints.csv) attributes 192 and 448 unconstrained endpoints respectively to tied write-mask pins. The synthetic memories, single-head scope and vectorless power estimates limit extrapolation. Neither route prices a complete re-feed controller, cross-pass memory, Q replay, arbitration, stalls, external spill or final division.

## Closest precedents

| Primary source | What overlaps and where the distinction lies |
|---|---|
| [Dao et al., FlashAttention, 2022, Algorithm 1, p. 5](https://arxiv.org/pdf/2205.14135#page=5) | The outer loop loads one KV block, then reloads each Q block and its previous output, sum and maximum. This directly anticipates the revisit order. It carries normalized O where this design carries u = ℓO. |
| [Nayak et al., FuseMax, MICRO 2024, Mapping 1, p. 10](https://arxiv.org/pdf/2406.10491#page=10) | The closest spatial mapping here. Within a bounded query group, key tiles enclose query tiles, with running numerator and denominator retained across key tiles. The inner key and query dimensions map to the 2D array. Head loops are outside the illustrated mapping. Its bounded group is a strong alternative to retaining every unfinished query. |
| [Lin et al., SystolicAttention, 2025, Fig. 7 and §4, pp. 5–7](https://arxiv.org/pdf/2507.11331#page=5) | Fuses attention in one systolic array with a comparator and accumulator. Its schedule preloads Q and streams K. This is a concrete counter-design for measuring which operand should stay resident. |
| [THiS-Acc, December 2026 preprint, §IV.B, p. 4](https://arxiv.org/pdf/2612.12722#page=4) | Reuses K inside a tile across shared heads and explicitly saves and restores the same three softmax quantities. It switches heads and prunes sparse GQA work. That differs from dense concurrent head rows sharing a column. |

These sources establish substantial precedent for the loop order, state and hardware tiling. The narrow question worth testing is the cost of concurrent head rows with per-column KV reuse and sequential state continuation through PE0. This review does not establish priority for that combination.

## Next falsifiable test

Extend the split MAC and VPU design with finite single-port SRAM banks for Q and state, count every access and stall, and sweep N across the capacity limit. A full-residency schedule needs up to H(N−C) × 776 B after the first pass when N > C and both Q and state are saved. At 32 heads, 8 MiB holds only 337 such positions before queues and alignment.

Compare all-query replay with a bounded query group that reloads KV for each group. Hold arithmetic, usable SRAM, ports, clock target and useful updates fixed. Check the tuple after every pass, then compare total clocks, external bytes and energy per completed prompt with the return path included. If reducing KV loads fails to offset the extra re-feed traffic at matched area and power, report that crossover. A positive hardware result also needs repaired hold timing and a multi-head route.
