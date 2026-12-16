# How far can clock gating take the four-context wave?

Even if every flip-flop clock pulse during standalone I/O disappeared for free, the wave would still spend 8.6% more energy than cached and 2.2% more than paired2 at the same nominal frequency. These estimates use the eight-token SantaCoder reuse trace, the existing SRAM gate model at 30 ps and zero incremental wire load, and 166.67 MHz. They describe one engine per design. They do not establish clock closure or silicon power.

| Engine | Clocks | Standalone I/O | SRAM-gated nJ | Maximum DFF clock saving, nJ | Remaining nJ | Remaining mW |
|---|---:|---:|---:|---:|---:|---:|
| score4 | 1,408 | 552 | 341.03 | 59.97 | 281.06 | 33.27 |
| cached | 3,080 | 776 | 277.55 | 18.75 | 258.81 | 14.00 |
| paired2 | 2,818 | 516 | 288.73 | 13.70 | 275.03 | 16.27 |

The [wave controller](rtl/wave_array.v) fills KV for 256 cycles, loads one Q for 32 and drains eight outputs for 264. The other seven Q loads overlap the 856-cycle compute window, including pipeline drain. [Cached](rtl/cached_array.v) separates all eight 32-cycle loads and 33-cycle drains from computation. [Paired2](rtl/cached_many.v) has two four-row groups, each with two upfront loads and two final drains. Its four internal replacements already overlap execution. All three pay the same KV fill.

## Equal power

Each comparison fixes the reference at its own estimated nominal power after applying the same gating fraction. The wave scales frequency linearly with available dynamic power at fixed leakage and voltage. Under ideal I/O gating, it runs at 41.46 MHz under cached's budget and 56.16 MHz under paired2's. Throughput ratios rise from 0.494 to 0.544 and from 0.578 to 0.674 respectively. For parity at those caps the wave would need to shed another 98.75 or 70.54 nJ of dynamic energy per job. Its entire remaining DFF clock term is 92.99 nJ. Even eliminating that term cannot tie cached in this model. If the references stay at nominal frequency, the wave ties their throughput at budgets of 19.35 and 20.44 mW respectively.

## What could actually be gated?

The K ring is a first candidate because its 128 pairs of halfwords account for 4,096 logical bits. The six-cycle U link and three-cycle masked bypass account for another 1,152. At the mapped average per-flop clock cost across 13,145 DFFs, stopping those delays for 552 clocks would save roughly 18.7 and 5.3 nJ respectively if all survive flattening. These estimates partition the ceiling. They are not separately measured savings. A real design must keep I/O and sequencing live, flush valid tags, ensure cold ring replacement and check back-to-back starts. The full-stop case ignores those requirements and added gating overhead.

Run `python -B analysis/wave_clock_budget.py` from the repository root. The [energy table](../results/stationary/clock_budget.csv) and [cap comparison](../results/stationary/clock_budget_comparison.csv) include both traces and 0%, 50% and 100% coverage. The script matches cycle counts, SRAM accesses and output hashes within each design. It subtracts only the [replay](asic/replay_net.py) average DFF clock internal and pin charging term multiplied by covered cycles. The replay does not resolve clock cost per phase, so this is an optimistic bound within the average-cost model. Logic, data transitions, SRAM gating, leakage and physical wiring assumptions stay fixed. The cap comparison distinguishes the supply budget needed for parity from the maximum permitted nominal wave power at the reference budget.
