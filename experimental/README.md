# What makes multi-pass MQA pay off?

**Follow-up** · [Adaptive scheduler and finite-memory experiments](adaptive.md) revisit the idealized prefill comparison below with a banked carry buffer, explicit DMA traffic, finite queues and synthesized scheduler control.

Experiments on the local revision of ddf5b18, 15 December 2026. All times are modeled cycles. These tests explore two different workloads. Prefill processes every causal query. Decode processes one query per head against an existing cache. Each uses 64 query heads sharing one KV head, dimension 128 and FP16 input and output traffic.

**The best paper lead is deciding when to reread KV to keep the partial outputs on chip.** It helped in 136 of 360 prefill configurations that overflowed 32 MiB at FP32. The remaining 224 favored spilling state. The crossover depends on compute throughput and repeated pipeline fills. This is a hypothesis for hardware evaluation. The generic ideas of tiling, carrying state and changing loop order already have precedent.

## 1. Causal prefill with finite storage

Each unfinished query needs a running maximum, a denominator and 128 numerator elements per head. In a four-pass scan over 8,192 tokens, 6,144 queries survive the first pass. Their FP32 state occupies **195 MiB**. The 2,048 KV positions occupy just 1 MiB of shared FP16 payload. Reporting only KV capacity leaves out the larger requirement.

I tested two schedules with 32 MiB dedicated to state, 512 B/cycle, four passes, no merge extensions and 16 lower MACs per PE.

| Schedule | Cycles | Total external bytes |
|---|---:|---:|
| All state fits, hypothetical 195 MiB | 925,738 | 473,956,352 |
| Keep what fits and spill the remainder | 2,130,058 | 1,090,568,192 |
| Seven query groups, reload each needed KV prefix | 1,010,322 | 492,830,720 |

Grouping was **2.11× faster than spilling** at that point. It added 18,874,368 bytes of KV reads to avoid 616,611,840 bytes of state transfers. It still took 9.1% more cycles than ideal retention. The first group processes the 2,048 queries completed immediately plus 1,008 that fit across the boundary. Later groups each take up to 1,008 more. They restart at KV position zero and stop after the last required tile. Every active query is reread on each pass in both schedules. Both compute full diagonal rectangles and mask future positions.

| Lower MACs per PE | Spill cycles | Grouped cycles | Faster |
|---:|---:|---:|---|
| 1 | 3,702,314 | 8,566,226 | Spill |
| 2 | 2,195,578 | 4,284,626 | Spill |
| 4 | 2,130,058 | 2,143,826 | Spill |
| 8 | 2,130,058 | 1,250,674 | Group |
| 16 | 2,130,058 | 1,010,322 | Group |

The [capacity experiment](../analysis/experiment_carry.py) covers 750 causal cases × two state widths × five capacities. It uses the original analytical pipeline and charges 14 cycles per handoff per group. The spill schedule packs complete all-head records, charges one write and one subsequent read per evicted state, and rounds each direction to link beats. The main comparison overlaps compute with aggregate DRAM service within each pass. A second column serializes spill service. Both assume ideal local ports and omit DRAM transaction overhead. At zero storage a multi-pass grouped schedule is unavailable. FP16 state is a traffic sensitivity only.

The [corrected reference sweep](../analysis/reuse_full_sweep.py) skips wholly future 64×64 tiles and uses archived QK and AV tile costs. Its peak 1.753× is relative throughput per **lower MAC** under ideal retention. Upper arithmetic, interconnect, storage area and reference softmax service are outside this normalization. No equal-area claim or GPU speedup follows.

## 2. Decode on a folded array

In the [event model](../analysis/decode_events.py), compare a conventional packed state return after every pass with keeping the state at the reached edge and reversing the next traversal. Logical KV order stays fixed. At T=8,192 with 2,048 columns, a 512 B/cycle input and a 512 B/cycle return link, each of three boundaries returns 33,280 bytes in 65 cycles.

| Schedule | Full tile loaded first | Refill overlaps traversal |
|---|---:|---:|
| Shared feedback | 66,559 | 58,371 |
| Alternating direction, zero turnaround | 66,364 | 58,176 |
| Compact query-resident stream | 57,600 | 57,600 |

Reversal saves **0.293%** with a full refill. A 65-cycle turnaround per boundary or a 0.293% drop in frequency erases it. At a 64 B/cycle return link the saving rises to 2.30%. Across 240 rows, reversal lost to the compact stream 238 times and tied twice. Link settings repeat some controls. The array uses a serial dot unit and 128 vector lanes at each PE. The stream sizes rotating dot units to demand, 19 per head here, and uses one 128-lane vector unit per head. These resource counts differ.

## 3. One running state or several?

The [fixed-resource experiment](../analysis/experiment_decode.py) holds 32 serial dot MACs, 128 vector lanes and a pair of exponential units per head, 128 shared KV slots and capacity for 32 states per head. Split the lanes evenly among S independent states and assign key j to j modulo S. Each dot takes 128 cycles. A vector update takes 3S cycles. A final serial merge costs (S−1) × (ceil(33,280 / return bandwidth) + 8 + 6S) cycles.

At T=8,192, 512 B/cycle on each link, four-cycle exp latency and four-cycle exp issue spacing, the apparent gain from four states disappears when one state can issue the next rescaling factors before the prior vector update finishes.

| Schedule | One state | Four states |
|---|---:|---:|
| Wait for entire update | 57,600 | 33,327 |
| Overlap exp with prior vector | 33,027 | 33,327 |

The next maximum depends only on the current maximum and next score. Numerator and denominator updates still consume factors in order. With max folded into exp issue, one state won all 72 overlapping comparisons. With serialized updates, four states won 40, two won 4 and one won 28. This grid covers six lengths from 65 through 131,072, three input bandwidths, two return bandwidths, two exp issue spacings and six stripe counts.

**The result changes when max feedback takes longer.** A separate 324-row sweep adds a pipelined comparator with a same-state dependency of L cycles. At the above rates the dot units and exponential units can each sustain one token every four cycles. Two states can hide up to eight cycles of max feedback.

| Comparator cycles | One state | Two states | Four states |
|---:|---:|---:|---:|
| 0 | 33,027 | 33,115 | 33,327 |
| 4 | 33,031 | 33,119 | 33,331 |
| 5 | 41,223 | 33,120 | 33,332 |
| 8 | 65,799 | 33,123 | 33,335 |

At 32 B/cycle the KV pair alone takes 16 cycles and one state wins for every L tested. All decode models assume ideal multicast, one cycle of skew per head, separate input and return links, FP32 state and equal clocks. They include cold Q/K/V and final output traffic. They omit cache append, final division and conversion latency, bank conflicts, routing and other layers.

## Reproduce and inspect

From the repository root use Python 3.10+ with NumPy and Icarus Verilog with SystemVerilog support. Run without Python optimization so assertions stay enabled.

```powershell
python -B analysis/check_accounting.py
python -B -X utf8 analysis/reuse_full_sweep.py
python -B analysis/experiment_carry.py
python -B analysis/check_carry_math.py
python -B analysis/decode_events.py --self-test
python -B analysis/experiment_decode.py
python -B analysis/check_decode_math.py
python -B experimental/rtl/check_icarus.py
```

The CSVs and JSON traces are generated locally under the ignored results directory. The first two data files are [prefill](../results/data/reuse_full_sweep.csv) and [capacity sensitivity](../results/data/carry_sensitivity.csv). Decode outputs include [arrays](../results/decode/arrays.csv), [stripes](../results/decode/stripes.csv), [max latency](../results/decode/max_sensitivity.csv) and [numerical errors](../results/decode/numeric.csv).

* Six accounting tests passed. All 7,500 capacity cases checked traffic and timing bounds. Feasible grouped schedules checked query reads, final writes and MAC counts against the ungrouped schedule.
* [Causal checks](../analysis/check_carry_math.py) verified exact prefix coverage through the last required tile and one final write per query. FP32 block attention for one head matched an FP64 reference within 9.01 × 10⁻⁷ on the tested inputs. The two 8,192-token cases sampled 20 and 92 boundary queries for arithmetic. Short cases checked all queries.
* [Decode checks](../analysis/check_decode_math.py) passed 31 comparisons against FP64, worst absolute error 8.13 × 10⁻⁷ before output conversion. Delaying rescaling factors preserved FP32 results exactly in those cases. Twelve trace replays checked KV order.
* The [RTL tests and Windows compiler workaround](rtl/README.md) passed 1,056 control jobs and 16 reset aborts using opaque tags. A separate SystemVerilog scoreboard matched 216 Python schedules. Both use the same timing assumptions. Floating-point hardware, synthesis, power and physical timing remain open.

## What would change the paper decision?

1. Implement a banked carry buffer with an explicit per-cycle read/write trace. Check the 4-to-8 MAC crossover including actual stalls and DRAM bursts. Compare grouped execution with an optimized query-resident tiled baseline at the same total memory and arithmetic budget.
2. Synthesize the maximum, exponential and vector recurrence with one and two states. Measure sustainable issue interval, area and clock. A measured dependency of five or more cycles at this operating point would justify testing the two-state design further.
3. Test any schedule selector on held-out lengths, head counts and bandwidths. Report the loss against the fastest measured schedule for each case, including the cost of switching. Claim novelty only after checking existing loop-order and memory-aware attention scheduling work.
