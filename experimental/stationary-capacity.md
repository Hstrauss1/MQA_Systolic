# How much state must return to PE0?

**A 32-head array needs 16,640 bytes of online state per unfinished query, or 24,832 bytes if it also retains Q.** At eight lanes the steady-state stream can consume 469 bytes per clock just to read and rewrite that state. More SRAM alone can make the array slower if traffic moves onto a narrow scratch path.

Every schedule here uses the original stationary-KV dataflow. Load a contiguous KV tile into the same C columns, issue query packets at PE0, drain the last column, save unfinished states and reload the columns. The next pass presents Q and its saved maximum, denominator and numerator at PE0. A new group starts back at KV index zero. Every query visits its exact causal prefix in increasing key order.

## Capacity and traffic

The [public trace protocol](real-workloads.md) supplies 8,819 code and 19,366 conversation lengths. The [banked linked geometry](banked-gap.md) provides 329 W4 columns at 115 clocks per step and 196 W8 columns at 71 clocks. There are 32 heads, one shared KV head, d=128, FP16 Q/K/V and projected final O, and FP32 online state. Each KV token costs 512 bytes. Q is 8,192 bytes and the state is 32 × 130 × 4 bytes. An 8 MiB memory holds 504 state-only records or 337 state-plus-Q records. Capacities below count live payload, before macro rounding, tags, FIFOs and control.

| Pooled context percentile | Tokens | W4 state MiB | W4 with Q | W8 state MiB | W8 with Q |
|---|---:|---:|---:|---:|---:|
| 50 | 1,046 | 11.38 | 16.98 | 13.49 | 20.13 |
| 90 | 4,073 | 59.41 | 88.66 | 61.52 | 91.81 |
| 95 | 4,141 | 60.49 | 90.27 | 62.60 | 93.42 |
| 99 | 7,435 | 112.77 | 168.28 | 114.88 | 171.43 |
| Maximum | 14,050 | 217.74 | 324.94 | 219.85 | 328.09 |

[Per-trace capacity percentiles](../results/stationary/capacity_thresholds.csv) · [Full frequency-weighted sweep](../results/stationary/capacity.csv) · [Lengths and boundary examples](../results/stationary/capacity_cases.csv)

With n queries, after p full tiles there are max(0,n−pC) unfinished packets. Thus peak live carry in a single scan occurs just after tile one. For n = bC+r, total PE0 injections are P = Cb(b+1)/2 + r(b+1). Exactly P−n are reinjections. With S resident state slots the number of records written out to DRAM and later restored is the sum of max(0,n−pC−S) over positive p. The longest-lived suffix stays on chip. Each off-chip record costs two state transfers. Q is reread each time unless it is explicitly cached.

## Fill the final groups first

The existing [front-filled grouping](../analysis/experiment_carry.py) gives the first group C+S queries and every later group up to S. That leaves a short final group, which still scans the longest prefix. Instead, for n>C choose G = ceil((n−C)/S). Make group endpoints **n−(G−1)S, n−(G−2)S, …, n**. Stop each group at its own final key and mask unused columns. The first C queries retire on their first pass. Every later group fits in S slots. For n≤C run once.

This is optimal for total KV loads and tile count among contiguous, ascending, no-spill groups starting from key zero with a fixed C. After any endpoint, each remaining group can cover at most S queries, so every endpoint must be at least its value in this construction. Extra groups only add positive prefix work. The argument does not establish minimum latency. Each group still pays for filling and draining all physical columns. With T tile launches, the array spends P+(C−1)T steps, of which n(n+1)/2 column-steps are useful. Grouping changes the number of tile launches. It preserves both P and the PE0 payload.

| 8 MiB, mean per request | W4 scan | W4 final groups first | W8 scan | W8 final groups first |
|---|---:|---:|---:|---:|
| Requests with state spills | 17,515 | 0 | 17,962 | 0 |
| State spill MB | 139.68 | 0 | 245.13 | 0 |
| KV loads MB | 0.73 | 2.54 | 0.73 | 2.55 |
| Total DRAM MB | 211.71 | 73.83 | 353.30 | 109.98 |
| Payload entering PE0 MB | 156.62 | 156.62 | 266.18 | 266.18 |
| Tile launches | 4.94 | 16.55 | 7.84 | 26.96 |
| Useful fraction of column-steps | 73.41% | 51.39% | 82.92% | 64.67% |
| Latency floor at 128 B/clock, ms | 8.959 | 8.193 | 13.990 | 7.813 |
| Latency floor at 512 B/clock, ms | 5.348 | 8.119 | 4.836 | 7.738 |

These full-distribution floors assume fixed-depth blocking tiles with the same serial KV fetch, 128/W clocks per installed token and 14-clock command as the linked replay. Within a tile take the maximum of wavefront clocks, external payload time, single-port scratch service and each local edge port. They omit row opens, turns, response latency and conflicts. They are lower bounds only under these specific scheduling and service assumptions. The clock is 5 ns.

## Does it actually help the modeled schedule?

The [finite-FIFO sample](../results/stationary/capacity_events.csv) uses 24 equal-count strata per service. The median length of each stratum receives its exact request count, giving 48 distinct representative lengths. All policies use the [same event simulator](../analysis/adaptive_prefill.py) with a different tile list. Both local edge ports provide 512 B/clock. The 256 B/clock scratch has sixteen 16-byte single-port banks. A shared DRAM channel charges 64-byte bursts, 64 KiB rows, 24 clocks per open, eight per turn and 40 return clocks. Two four-query FIFO entries allow overlap. These sampled means and the full-distribution bounds have different weighting inputs. Compare policies within each table.

| 8 MiB, sampled ms | Single scan | Front-filled | Final groups first | Up to 2S with spills | Final groups first, Q cached |
|---|---:|---:|---:|---:|---:|
| W4, 128 B/clock | 10.157 | 8.694 | 8.145 | 9.033 | 9.669 |
| W4, 512 B/clock | 5.274 | 8.513 | 7.994 | 6.367 | 9.544 |
| W8, 128 B/clock | 15.623 | 8.235 | 8.121 | 12.643 | 10.669 |
| W8, 512 B/clock | 6.360 | 7.804 | 7.700 | 6.684 | 10.524 |

At slow DRAM the proposed grouping saves 19.8% at W4 and 48.0% at W8 against a single scan. Fast DRAM reverses the result at this capacity. Caching Q brings external traffic to about 27 MB per job but fits fewer live records. It stores Q once and only rewrites the updated FP32 fields. The alternative 2S cap doubles group size and allows the excess state to spill. [Per-service event results](../results/stationary/capacity_event_means.csv)

**Test the SRAM path before buying more capacity.** At full steady state W4 needs 33,280/115 ≈ 289 B/clock and W8 needs 33,280/71 ≈ 469 B/clock to read and rewrite state each step. Reading a cached Q adds another 8,192 bytes per step, pushing W8 to 584 B/clock. With 512 B/clock DRAM and 32 MiB of scratch, widening the scratch from 256 to 512 B/clock changes sampled W8 grouped latency from 7.021 to 4.908 ms. At the wider port the matched single scan takes 5.155 ms, so grouping saves **4.8%**. At 64 MiB the corresponding means are 4.722 and 4.781 ms. Each capacity point assumes the same PE count and omits extra SRAM area, wiring and energy. Treat the [port sweep](../results/stationary/capacity_ports.csv) as a hardware sensitivity, not an equal-die-area result.

When both Q and state must come from the loop SRAM, the corresponding W8 grouped times are **5.444 ms at 32 MiB** and **5.176 ms at 64 MiB** with 512 B/clock on each memory path. The 4.908 ms result above rereads Q from DRAM on every pass. Both routes reintroduce Q at PE0.

## Checks and reproduction

For the [one-head eight-token SRAM loop](../results/stationary/loop_checks.csv), C=2 gives 20 PE0 injections, 12 restores, 24 steps and 8 installs. Computation and installation cost 24×115 + 8×32 = **3,016 clocks**. Six live packets consume 3,120 bytes of state or 4,656 bytes including Q. This excludes the additional external service assumed in the scaling model. The checker follows the [actual saved and prior state hashes](../results/stationary/prefixes.csv) under all five schedules, enumerates short and nondivisible tails and matches traffic, steps and installations against all 8,238 prior banked linked replay records. The larger group schedules and their timing remain software projections.

Generate the public inputs, prior linked replay and stationary RTL tables before running at the repository root.

```powershell
python -B analysis/stationary_capacity.py
python -B analysis/stationary_capacity.py --events
python -B analysis/stationary_capacity.py --ports
python -B analysis/check_stationary_capacity.py -v
```
