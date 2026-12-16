# More columns or more arithmetic lanes under bursty demand?

The four-lane array can win by reducing passes and external traffic. Its margin depends on the schedule and the time scale of memory contention. At 8,192 tokens and constant 224 B/cycle, the best fixed schedules favor C4 by a cycle ratio of 1.112. A bursty profile with that same expected service gives 0.992, narrowly favoring C8. The [comparison matrix](../results/width/bursts/comparison.svg) shows the full sweep.

## Controlled comparison

The budget is 256 × 32 mapped eight-lane PEs at 70,731.794 µm² each, or 579.434856448 mm² of cell area. Under that same ceiling, 435 × 32 four-lane PEs at 41,555.584 µm² each use 578.453729280 mm². The remaining space cannot fit one more complete column. Both designs assume a 5 ns clock, 32 query heads, dimension 128, 16 carry banks at 16 bytes each per cycle, 8 MiB carry storage, 64 KiB logical DRAM rows, four-query DMA batches and two FIFO slots per direction.

| Design | Columns | Measured PE issue interval | Passes at 8,192 tokens | Spill-policy DRAM at 8,192 tokens |
|---|---:|---:|---:|---:|
| C4 | 435 | 115 cycles | 19 | 2,871,622,144 B |
| C8 | 256 | 71 cycles | 32 | 4,892,647,424 B |

The issue intervals come from the existing single-PE RTL experiment. The [array model](../analysis/experiment_width.py) uses one interval per pipeline step and keeps the same finite buffers, row timing and backpressure as the [prefill simulator](../analysis/adaptive_prefill.py). Array timing is a projection. Mapped PE area excludes memories, interconnect, physical overhead and the control path. C4 needs more per-column storage. Actual chip area and achieved frequency may differ.

The study uses 13 lengths. They include the earlier 1,792 to 1,920 crossing and two pairs just before and after adding a pass. The jump from 2,048 to 2,049 affects C8. The jump from 2,175 to 2,176 affects C4. No interpolation to an exact threshold is assumed.

## Paired interference protocol

One cold job begins at cycle zero. All designs and scheduling policies see the same external service calendar at a given absolute time. The calendar runs during compute, queue stalls and row opens. It can change in the middle of a data transfer. The time spent at each rate can differ between designs because they finish at different times.

* **Constant controls** use 128, 224, 320, 416 or 512 bytes per cycle. The three intermediate rates match the expected raw capacity of the stochastic cases.
* **Periodic sensitivity** alternates between 128 and 512 B/cycle for equal half-periods. Periods are 8,190, 131,070, 2,097,150 and 33,554,430 cycles. Eight phases, each an odd sixteenth of the period rounded down, keep jobs away from exact transition starts.
* **Nonperiodic bursts** alternate low and high service with independent geometric run lengths. For slow-state share q and expected duration D of a low/high pair, the mean runs last qD and (1−q)D cycles. The study crosses q ∈ {¼, ½, ¾} with D ∈ {32,768, 524,288, 8,388,608}. Each combination has 16 seeded traces. Starting states are stratified to give exactly the stationary share in each eight-trace half. The geometric distribution makes a residual run statistically equivalent to a fresh run.

Each trace is reused across all lengths. Different lengths on one trace are paired observations. Each stochastic cell has 16 draws with fixed initial-state counts. Reported spreads are sample outcomes on these synthetic schedules, without an assumption that the traffic represents a particular device.

The three fixed schedules are spill, grouped KV replay, and hybrid replay retaining Q with the state. At each design, length and traffic condition, **best fixed** chooses the policy minimizing total cycles across the traces for that cell. It cannot respond to the seed. This is an optimistic in-sample baseline. The held-out comparison freezes each policy using the first eight traces and scores the last eight. The per-trace oracle instead chooses a policy after seeing every outcome.

The first-transfer selector pays four cycles after the first mandatory KV load. It uses the existing geometry estimator at 128 or 512 B/cycle according to the load-time midpoint. C4 and C8 read different tile sizes, so their observations and choices can disagree. Every result includes the load only once. A positive probe saving means fewer cycles than the best fixed policy on the same design.

All C4/C8 comparisons below use **C8 total cycles divided by C4 total cycles**, so a ratio above one favors C4. A statistic over several traces sums cycles before division.

To check sensitivity to the seeds, the script samples 2,000 sets of 16 traces with replacement per stochastic cell. Each draw keeps C4 and C8 paired, preserves the counts starting slow and fast, and reselects each design's best fixed policy. The 2.5th and 97.5th percentiles describe the variation under this resampling scheme. They exclude modeling error, and small strata can have as few as four distinct traces. No simultaneous confidence claim is intended.

## Why policy selection changes the crossover

At 512 B/cycle the original spill crossover reproduces. C8 takes 751,036 cycles against C4's 758,346 at 1,792 tokens. At 1,920 tokens C8 takes 858,546 against C4's 846,930. Both designs prefer spill at both lengths. The initial margin is under 1.4% in either direction.

At **128 B/cycle** a forced-spill comparison gives a very different answer from allowing each architecture to choose its fixed schedule.

| Tokens | C4 spill | C8 spill | C4 best fixed | C8 best fixed | Fixed ratio |
|---:|---:|---:|---:|---:|---:|
| 1,792 | 1,081,715 | 1,574,610 | 1,081,715 spill | 1,136,628 group | 1.051 |
| 1,920 | 1,256,904 | 1,860,080 | 1,256,904 spill | 1,221,728 group | 0.972 |
| 2,048 | 1,434,507 | 2,141,724 | 1,434,507 spill | 1,304,056 group | 0.909 |
| 8,192 | 25,917,213 | 42,892,804 | 19,473,847 group | 18,804,832 group | 0.966 |

At 8,192 tokens grouping reduces C8 traffic from 4.89 GB to 1.21 GB. Replaying tiles trades additional array launches for fewer transfers of partially accumulated state. With spill fixed on both designs the ratio is 1.655. With grouping on both it is 0.966. C8's faster update interval can matter again once the large spill stream is removed. The 128 B/cycle sweep has no single monotonic crossover. C4 wins only at 1,024, 1,280 and 1,792 of the 13 sampled lengths.

## Equal raw mean, different timing

All periodic cases give the same long-run raw 320 B/cycle as the constant 320 B/cycle control. Each schedule can sample a different fraction of low-bandwidth cycles over a finite job.

| Period in cycles | Fixed ratio at 2,048 | C4 wins, 2,048 | Probe ratio at 2,048 | Fixed ratio at 8,192 | C4 wins, 8,192 |
|---|---:|---:|---:|---:|---:|
| Constant 320 | 1.233 | 1 / 1 | 1.233 | 1.400 | 1 / 1 |
| 8,190 | 1.188 | 8 / 8 | 1.208 | 1.302 | 8 / 8 |
| 131,070 | 1.127 | 8 / 8 | 1.140 | 1.243 | 8 / 8 |
| 2,097,150 | 1.115 | 6 / 8 | 1.150 | 1.243 | 8 / 8 |
| 33,554,430 | 1.061 | 4 / 8 | 0.958 | 1.235 | 6 / 8 |

All four periodic profiles first favor C4 in aggregate at 1,280 tokens, after C8 wins at 1,024. Individual phases tell a different story. For the longest period at 8,192, the ratio spans **0.890 to 1.757** across phases. At 2,048 the probe saves C8 9.69% against its fixed policy while C4 sees almost no change. This flips the aggregate winner. At 8,192 the same probe costs both designs additional cycles at every tested period in aggregate.

## Nonperiodic interference

The sweep contains 2,353 paired jobs over 181 calendars. Of the 117 random-burst conditions including length, C4 wins 88 under the best fixed schedules. A constant link at the expected raw mean changes the winner in 13 conditions. The paired resampling range spans parity in 21. Freezing the fixed schedules on eight seeds and evaluating the other eight changes the winning design in two conditions. Both occur with the longest runs and 75% slow service, at 1,536 and 8,192 tokens.

The table compares designs at **8,192 tokens**. Each row uses 16 traces. The percentile range covers resampled fixed-policy ratios. The held-out column uses eight test jobs.

| Slow share | Mean pair cycles | Fixed | Resampled range | C4 wins | Held out | Probe |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 32,768 | 1.472 | 1.469–1.476 | 16 | 1.475 | 1.332 |
| 25% | 524,288 | 1.457 | 1.443–1.473 | 16 | 1.457 | 1.286 |
| 25% | 8,388,608 | 1.433 | 1.392–1.483 | 16 | 1.418 | 1.260 |
| 50% | 32,768 | 1.251 | 1.240–1.261 | 16 | 1.253 | 1.190 |
| 50% | 524,288 | 1.233 | 1.205–1.259 | 16 | 1.238 | 1.176 |
| 50% | 8,388,608 | 1.247 | 1.137–1.371 | 14 | 1.401 | 1.162 |
| 75% | 32,768 | 0.992 | 0.987–0.997 | 4 | 0.991 | 1.099 |
| 75% | 524,288 | 0.986 | 0.963–1.009 | 7 | 0.972 | 1.105 |
| 75% | 8,388,608 | 1.032 | 0.963–1.121 | 10 | 0.970 | 1.121 |

The clearest counterexample to using average bandwidth alone occurs at 8,192 tokens. When the channel is slow 75% of the time and a pair of runs averages 32,768 cycles, C4 with spill totals 300,615,573 cycles over 16 traces. C8 with grouping totals 298,127,925 and wins on 12 traces. The held-out ratio is 0.991. Over the actual running times, raw service averages 224.65 B/cycle for C4 and 224.69 for C8, including unused cycles. At a constant 224 B/cycle, the same policies give C4 16,551,849 cycles and C8 18,411,994 per job. Bursts impose a larger cost on C4's spill stream than on C8's grouped replay.

For that same burst profile, imposing spill on both designs yields 1.537. Letting each probe its first load yields 1.099. The change from 0.992 to 1.099 comes from **both designs slowing down** against their fixed choices. The probe adds 2.69% to C4 and 13.84% to C8. Its first measurement has little predictive value for a job lasting millions of cycles with frequent state changes.

The probe does sometimes help C8. With 50% slow service and the longest random runs, it cuts C8 time at 2,048 tokens by 9.75%, changing the ratio from 1.103 to 0.996. Across the full length mix with one fixed policy per profile, probing saves C8 2.64% and 2.14% in the two longest-run profiles with 25% and 50% slow service. C8 loses time in the other seven profiles. C4 loses time in all nine.

The strongest result here is that buying more columns wins consistently at 8,192 under the six lighter burst profiles. Heavy interference leaves the designs close enough that policy choice, sample variation and excluded hardware costs could each decide the outcome. A hardware study should replay measured memory traces, include per-column storage and routing, and compare against a fixed schedule selected on separate traces. A universal prompt-length cutoff would hide these effects.

## Reproduction

Start at the repository root with Python assertions enabled. Run the [width setup](width.md#reproduce) through the flat `analysis/experiment_width.py` step to provide `results/width/mapped.csv`. The optional regression against the original fixed-bandwidth experiment also requires `results/width/columns_vs_lanes.csv`.

```powershell
python -B analysis/check_width_bursts.py
python -B analysis/width_bursts.py --trials 16 --jobs 2
python -B analysis/check_width_bursts.py --audit
```

The [sweep](../analysis/width_bursts.py) writes to `results/width/bursts/`. The [checks](../analysis/check_width_bursts.py) include a cycle-by-cycle oracle for 600 transfers, access-order invariance, steady controls, stratified sampling, separated training and test jobs, and independent formulas for pass counts and spill traffic. The audit checks the generated records, recomputes the first KV completion cycle by cycle and validates policy totals. Running with `--summarize-only` rebuilds the summary files and figure from a completed `jobs.csv`.

* [jobs.csv](../results/width/bursts/jobs.csv) records one pair of designs per calendar and length, with all fixed and probed cycles. The stochastic seed, first rate and first change time identify the trace.
* [summary.csv](../results/width/bursts/summary.csv) groups by condition and prompt length. The `scale` column denotes B/cycle for constant service, period in cycles for periodic service, and expected low/high pair duration in cycles for random service.
* [duty.csv](../results/width/bursts/duty.csv) selects one fixed policy per design, prompt length and slow-state share across all three burst durations.
* [workloads.csv](../results/width/bursts/workloads.csv) selects one fixed policy across all lengths per design and burst profile. It assigns equal job counts per length, so long jobs have greater influence on the total cycles.
