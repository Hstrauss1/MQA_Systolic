# Continuous bidirectional KV waves for causal prefill

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**Alternating the direction of the key stream removes the repeated full-array drain.** A column can finish an old query and immediately begin its next one. At the same area allowance the eight-lane model averages **3.63560 ms versus 3.70619 ms for fused dual broadcast**, saving 1.90% across 28,185 requests. Width four saves 2.52% within its width. This is a scheduling result for one attention layer. The 32-head estimates are projections using real context lengths. Small RTL establishes the four-lane schedule on one exact geometry.

| Fixed design | Code ms | Conversation ms | Pooled ms | Requests faster than same-width dual |
|---|---:|---:|---:|---:|
| W4 fused dual, 178 + 178 | 6.94573 | 2.34660 | 3.78565 | |
| W4 continuous, 354 positions | 6.76599 | 2.28954 | 3.69021 | 20,858 |
| W8 fused dual, 109 + 108 | 6.87416 | 2.26355 | 3.70619 | |
| W8 previous fused pair, 216 | 6.91064 | 2.27937 | 3.72848 | 7,175 |
| W8 continuous, 216 positions | 6.76158 | 2.21207 | 3.63560 | 21,843 |

[8,238 width and length rows](../results/cluster/pipeline_lengths.csv) · [Request-weighted totals](../results/cluster/pipeline_summary.csv) · [Area and timing sensitivity](../results/cluster/pipeline_sensitivity.csv) · [Per-length dual bounds](../results/cluster/pipeline_bounds.csv)

## How a column changes queries without a barrier

Index columns by j from 0 to C−1. A query q must consume exactly q+1 keys, always in increasing key order. Write S for the slot when a forward wave first enters the left end. Consider the next 2C queries beginning at index a.

| Wave | Query in column j | Starts | Ends, exclusive |
|---|---|---|---|
| Forward | a + 2(C−1−j) | S + j | S + a + 2C−1−j |
| Reverse | a + 1 + 2j | S + a + 2C−1−j | S + 2a + 2C + 1 + j |

The first row's ending times are exactly a reverse-moving wave. The second row's endings are exactly the next forward wave. The two query sets partition the entire 2C range into even and odd offsets. Every participating column is busy from the start of its first forward wave to the end of its last reverse wave. Each change moves a single position per slot, so one Q port and one O port suffice.

Start with a broadcast of ascending query indices. For an initial partial width r, columns j≥r preload their future query. When the total tile count is odd, process the short initial tile as a separate broadcast before a full ascending broadcast. Always close with one contiguous descending wave q = n−1−j, finishing together at S+n. A single-tile request uses only the ascending broadcast and releases its final states diagonally.

For C=4 and n=16 the physical order is particularly simple.

| Wave | Queries by column | First slot by column |
|---|---|---|
| Broadcast | 0, 1, 2, 3 | 0, 0, 0, 0 |
| Forward | 10, 8, 6, 4 | 1, 2, 3, 4 |
| Reverse | 5, 7, 9, 11 | 12, 11, 10, 9 |
| Final forward | 15, 14, 13, 12 | 18, 19, 20, 21 |

All four columns finish at slot 34. The [small W4 H1 RTL](../results/cluster/compact.csv) reports 4,170 clocks with independent inputs, including 128 startup clocks, 34×115 active clocks and 132 final drain clocks. The [matched dual](../results/cluster/dual16.csv) uses 36 active slots and finishes in 4,301 clocks. Both return identical output hashes on matched inputs. The continuous array reads 2,752 source words and 5,568 link words, with 5,568 link writes. The replay reproduces those counts. This fixed case colors scratch tokens by half and parity. The arbitrary-length model allows two source staging relays.

## Physical service and common costs

Both designs use the [same fused-service rules](cluster-trace.md), 580 mm² for compute and steering with 1% reserved for control, 32 query heads sharing one KV head, d=128, FP16 Q/K/V and O, FP32 online state, 5 ns clocks and 115/71 clocks per active W4/W8 key. Scratch provides 8 MiB at 256 B/clock. External traffic uses one 512 B/clock channel, 64-byte bursts, 64 KiB rows, 24 clocks per open, eight per turn and 40 return clocks. Local input and output each have a 512 B/clock port with two four-query FIFO slots. Initial KV and Q fills are cold and serial, unlike the small overlapped-input RTL. Both models exclude normalization, other layers, decode and batching.

Each Q and O row travels exactly once. The replay reserves individual 8 KiB rows at their physical addresses, including stride-two, reversed and short groups. It charges transfers crossing DRAM rows, tracks the two FIFO slots, and adds a hold when neighboring service windows collide. The old result takes 33 clocks to extract. Replacement Q loads during the final key of the old query. Old U drains during the next first key, which needs no prior U. There is no scratch staging of future Q or O and no assumption of packing the even or odd queries offline.

The [isolated W8 adapter](wide-turnover.md) now implements the shared-bank reload and reordered U stream. The [RTL records](../results/cluster/wide_turnover.csv) include input and output stalls. At full rate, 15 keys over five queries take 1,114 clocks, matching 16 input clocks, 15×71 arithmetic clocks and 33 output clocks. Full-array W8 control, FIFO integration across heads, added area, physical timing and contention behavior remain projected.

At most two injection streams overlap. If the next active source would fetch the same token parity as the preceding source, read it one slot early. Each can use its own staging relay. Two 128/W-clock source transfers fit the interval. Each physical link stores one token and chooses its input direction. When a direction reverses, the source of a new edge value and the consumer of an old one use opposite 1RW beat stripes. A token that will have no consumer is never written. The [independent checker](../analysis/pipeline_cluster_checks.py) replays token identities, physical memories, query order, source parity and changing edge direction.

**Optional lower-write implementation.** Group adjacent logical links A and B into pairs of physical token banks. Exchange ownership every key slot. The next A occupies old B's bank, preserving the data when the token travels left. The next B occupies old A's bank, preserving it when the token travels right. Inputs crossing a pair boundary still write, as does an unpaired final link. This works during a direction change as well. W8 requires 59.33 billion relay reads over the trace, and this option reduces local link writes from 59.33 to 29.82 billion tokens. Counts exclude the separately reported parity relay. Every token represents 64 words of 64 bits. The swapping implementation needs additional selection logic. The [small swap RTL](../results/cluster/compact_swap.csv) reduces local writes from 5,568 to 3,840 words, preserving the 4,170 clocks and matching output hashes.

## Sensitivity and a stronger rival

The cost model uses the prior [mapped PE and H32 overlay estimates](cluster-trace.md#resource-and-service-assumptions), four shared source buffers, C−1 inter-column stores, two parity stages and two 32W-bit muxes per column for direction and PE selection. The optional swapping path adds one more 32W-bit mux equivalent. The ordinary W4 and W8 layouts cost 578.867 and 579.806 mm² before physical clock and routing work. A grouped scratch estimate, physical wiring, whitespace, IO and clock trees are outside this arithmetic allowance.

| Pooled headroom | W4 | W8 |
|---|---:|---:|
| Clock period for equal latency to 5 ns dual | 5.12932 ns | 5.09709 ns |
| Average power premium for equal energy | 2.586% | 1.942% |
| Additional exposed clocks per active key | 3.077 | 1.410 |
| Further area before losing a column | 3,199 µm² | 899 µm² |
| Time saved versus exact best ordering with free IO | 0.265% | 0.252% |

With a common control reserve from 0% through 5%, W8 retains 1.79–1.92% savings versus the fused dual implementation. At 1%, losing four W8 positions leaves about 0.15% savings and losing five reverses the ranking. One exposed clock per key retains about 0.55% W8 savings. The power threshold is the ratio of the two weighted cycle totals minus one. It presumes the same clock and uses total time-weighted mean power. The clock threshold assumes service costs scale with period. Neither threshold demonstrates actual energy or timing closure.

The [stronger arithmetic comparison](../analysis/pipeline_cluster_sensitivity.py) searches every ordering of two fixed-width contiguous broadcast lanes with full blocks except for the first. It charges **zero IO, launch and synchronization time** to dual. Work backward from n. If x and y are block counts for lane widths b₀ and b₁, and k counts lane-1-before-lane-0 inversions in that backward sequence, the respective lane loads are

```text
x n − b₀ x(x−1)/2 − b₁ k
y n − b₁ y(y−1)/2 − b₀ (xy−k)
```

Every integer inversion count from 0 to xy can be formed by adjacent interchanges. Requiring the earliest block to fit lane 0 restricts k to [y,xy]. Requiring it to fit lane 1 restricts k to [0,x(y−1)]. Check only the nearest feasible integers to the intersection of the loads for each possible block count and earliest lane. The tests compare this optimum with exhaustive order enumeration on small widths.

At W8 the exact arithmetic optimum is 6.80523 ms on code, 2.20558 ms on conversation and 3.64479 ms pooled. The continuous design including IO beats this on code and pooled. Conversation alone favors the free-IO dual. Giving dual a free 218th position for equal halves lowers its arithmetic optimum to 3.62887 ms pooled. This bound covers a specific broadcast block family. It says nothing about arbitrary tile sizes, schedules with extra partial blocks or other attention architectures.

## What happens when bandwidth drops

Both schedules use the same [backpressure model](../analysis/pipeline_cluster_bandwidth.py). Each outstanding batch must have an available input FIFO and free output FIFO before turnover begins. Misses hold the affected arithmetic at a key boundary in whole-slot increments. A dual-lane transfer can stall one lane while the other continues its prefix. The alternating array pauses as a unit. Both use the same row opens, turnaround, response latency, cold fill and bandwidth calendar. The initial transfer of a window is issued with enough lead for the lowest rate. At 512 B/clock this replay exactly matches all 8,238 original cycle pairs.

| Fixed B/clock | W4 time saved | W8 time saved |
|---:|---:|---:|
| 512 | +2.521% | +1.905% |
| 384 | +2.312% | +1.812% |
| 320 | +2.157% | +1.137% |
| 256 | +1.922% | +0.198% |
| 224 | +1.728% | −0.486% |
| 192 | +1.521% | −1.264% |
| 160 | +0.420% | −2.376% |
| 128 | −0.917% | −3.736% |
| 64 | −6.424% | −9.617% |

The [full weighted sweep](../results/cluster/pipeline_bandwidth.csv) brackets a same-width pooled crossover between 128 and 160 B/clock for W4 and between 224 and 256 for W8. The W4 conversation trace already favors dual at 160. At 256 the W4 wave averages 3.73446 ms, ahead of both the W8 wave at 3.76616 ms and the fastest dual at 3.77362 ms. The faster arithmetic exposes more of the irregular row service. At 256, W8 incurs 563 million diagonal stall clocks against 404 million for dual across all requests. Neither transfers extra external payload.

### Bursty interference

The [calendar experiment](../results/cluster/pipeline_variable.csv) alternates between 128 and 512 B/clock for equal halves of each period. It advances in absolute cycles during arithmetic, waits and individual transfers. Each job starts at phase zero or half a period. The sample takes the median length of each of 48 equal-count strata per trace, with each median weighted by the exact stratum count. This yields [95 distinct lengths](../results/cluster/pipeline_variable_sample.csv) after deduplication. At a constant 320 B/clock the sampled W4 and W8 savings are 2.127% and 1.071%. They differ from the full traces by 0.030 and 0.065 percentage points.

| Period in clocks | W4 low start | W4 high start | W8 low start | W8 high start |
|---:|---:|---:|---:|---:|
| 512 | +2.056% | +2.052% | +0.773% | +0.776% |
| 8,192 | +1.408% | +1.364% | +0.224% | +0.180% |
| 65,536 | +1.033% | +1.495% | +0.612% | −0.247% |

W8 changes rank under the longest calendar at the same mean channel capacity. This is a synthetic phase sensitivity on a stratified sample. An actual memory-controller trace and larger buffers or alternative arbitration can change these thresholds.

## Reproduction

Generate the [Azure workload files](real-workloads.md) and [fused comparison](cluster-trace.md) first. Run with assertions enabled.

```powershell
python -B analysis/pipeline_cluster.py
python -B analysis/pipeline_cluster_sensitivity.py
python -B analysis/pipeline_cluster_checks.py -v
python -B analysis/pipeline_cluster_bandwidth.py
python -B analysis/pipeline_cluster_bandwidth.py --variable
python -B analysis/pipeline_cluster_bandwidth_checks.py -v
```

The [main model](../analysis/pipeline_cluster.py) uses the same columns and scheduler over all 28,185 requests. Both input hashes are verified. The summary reports sums over requests, including 8,819 code and 19,366 conversation entries. Startup already includes the cold KV transfer. The 4,119 context lengths are counts only. No prompts or generated text are used.
