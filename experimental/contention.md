# Can the first KV transfer predict interference through the whole prefill?

**Only in some regimes.** On the primary grid the first-transfer selector took 205,918,321 cycles. Choosing one policy per hardware configuration in hindsight took 205,768,659 cycles, 0.073% less relative to the fixed cost. A controller that can exploit a persistent bandwidth state may be useful. The experiment does not establish an advantage under fast-changing interference.

## Setup

The [variable channel](../analysis/variable_dram.py) keeps the [aggregate DRAM rules](dram.md) and changes available bandwidth at absolute cycle boundaries. A square wave provides 128 B/cycle for the first half of each period and 512 B/cycle for the second. Phase specifies the elapsed offset at job start. The clock runs through compute, waits, response latency and row opens. For each contiguous row segment, the channel finds the earliest cycle boundary at which accumulated byte capacity covers its rounded bursts. Unused capacity at the final beat is discarded. A transfer can experience multiple changes in bandwidth. The calendar is independent of the scheduler.

All jobs use the event simulator's 512 physical columns, 32 heads, 8 MiB carry SRAM and 64 KiB logical rows. Four hardware profiles pair lower MACs and SRAM banks as (2, 16), (8, 16), (8, 128) and (16, 128). Each runs 1,025, 2,048 and 3,073 tokens. The cross product of four profiles, three lengths, four periods and eight equally spaced phases gives 384 jobs. Each policy gets the same starting phase on an independently reset channel. This is a synthetic workload, not a trace of co-running programs.

* **Probe** uses the duration of the first compulsory KV load. A 262,144-byte transfer costs 648 cycles when fast and 2,184 when slow, including four row opens and fixed latency. The existing selector uses the slower profile if the load exceeds 1,416 cycles. The measurement is repeated in the evaluator only to reconstruct the controller input. The simulated job pays for this load once.
* **Recent** uses the mean available raw capacity over the 4,096 cycles immediately before job start. It assumes an ideal counter that sees unused capacity. This optimistic history can still be stale.
* **Mean** uses the known duty-cycle average of 320 B/cycle. All three controls use the same geometry estimator. Each makes one decision for the entire job, paying four selector cycles immediately after the first KV load. The delay shifts all subsequent traffic relative to the external calendar.
* **Static** chooses the cheapest of spill, group and hybrid in hindsight, without observing phase. The comparison below allows a separate static winner for each hardware, length and period. A second static baseline allows the split-Q hybrid variant as well. Neither pays the four-cycle decision cost. **Oracle** chooses the fastest of the three ordinary schedules separately for every phase.

## Primary sweep

Positive percentages denote saved cycles, computed as 100 × (1 − controller total / static total). The totals weight each job by its cycle count.

| Period in cycles | Static cycles | Probe | Recent | Mean | Probe picked a fastest policy |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 47,422,850 | −4.76% | −3.51% | −3.51% | 56 / 96 |
| 65,536 | 49,558,408 | −5.18% | −5.16% | −2.62% | 63 / 96 |
| 1,048,576 | 51,514,586 | −3.24% | −5.54% | −2.91% | 71 / 96 |
| 16,777,216 | 55,395,968 | +8.05% | +0.20% | −10.59% | 92 / 96 |
| Overall | 203,891,812 | −0.99% | −3.42% | −5.06% | 282 / 384 |

Allowing the static scheduler to know length but not period gives 205,039,970 cycles. The probe loses 0.43% there. Allowing the extra split-Q option for period-aware static schedules gives 203,862,602 cycles. The oracle takes 198,928,766 cycles. The hit count alone can mislead. Mean chooses a fastest schedule on 294 jobs, more than the probe, yet it uses 8,299,656 additional cycles overall.

The worst probe choice occurs at 2,048 tokens, two lower MACs, 16 banks, period 1,048,576 and phase 393,216. A slow first transfer selects grouping. Service becomes fast after 131,072 cycles. The probe spends 849,146 cycles while spill finishes in 563,290 cycles, a **50.75%** penalty. This example motivates testing predictions of the remaining time in the current regime before changing the policy.

## Start-phase sensitivity

The primary phases are 0, 1/8, …, 7/8 of the period. Two phases land on transitions, so the preceding 4,096 cycles can be misleading. A separate 384-job run shifts every phase by 1/16 period. The table counts transitions during the probe-selected schedule, including any during the first transfer.

| Period | Primary jobs crossing a transition | Shifted jobs crossing a transition | Shifted probe saving vs period-aware static | Shifted recent saving |
|---|---:|---:|---:|---:|
| 1,024 | 96 / 96 | 96 / 96 | −4.80% | −3.55% |
| 65,536 | 96 / 96 | 96 / 96 | −5.30% | −5.30% |
| 1,048,576 | 56 / 96 | 65 / 96 | −4.23% | −4.23% |
| 16,777,216 | 0 / 96 | 3 / 96 | +8.17% | +8.17% |
| Overall | 248 / 384 | 260 / 384 | −1.25% | −0.96% |

The shifted probe took 206,452,161 cycles, 0.65% above one policy per hardware profile. Its worst single-job penalty reached 59.45% relative to the phase oracle. The history result moves substantially with phase. The probe's largest gains occur where nearly all jobs see no switch. A claim that this probe reliably handles changes **within** a prefill would therefore be unsupported.

## Reproduce

Run from the repository root. The checks compare single-rate behavior with CarryDram and the original event simulator, compare 3,200 requests against explicit per-cycle service, verify burst conservation and confirm identical policy selection for identical first transfers despite different later rates.

    python -B analysis/check_contention.py
    python -B analysis/experiment_contention.py
    python -B analysis/experiment_contention.py --shift

[Experiment source](../analysis/experiment_contention.py) · [Checks](../analysis/check_contention.py). The generated directory `results/contention/` contains `jobs.csv` for individual decisions, `summary.csv` for period-aware static comparisons and `static.csv` for fixed winners with and without length information. Files with the `shifted_` prefix report the second start grid.

These synthetic schedules hold row timings and direction penalties constant, give interference an exogenous clock and assume no queueing by the other workload beyond its bandwidth share. Jobs start independently. The sums are comparative service times, not a closed-loop throughput measurement. Changing the mapping, request mix, arbitration rules or service process could change both the preferred policy and the value of probing.
