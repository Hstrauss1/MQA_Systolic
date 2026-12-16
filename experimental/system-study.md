# How fast is the multi-pass MQA array?

**The SRAM-backed four-lane array projects 16.79× over a dense, materialized implementation and 9.35× over causal unfused attention. Against a strong cached tiled design it loses.** For 28,185 requests, linked four-lane latency averages 5.442 ms and cached eight-lane latency averages 5.137 ms. The latter cuts latency by 5.60%. These are single-layer prefill projections.

[Raw speedups](../results/real/speedups.csv) · [Per-length data](../results/real/sram_per_length_512_0.csv) · [CPU and RTL replay](activations.md) · [FPGA routing](fpga.md) · [Matched SRAM area](combined-map.md)

![Latency and KV broadcast sensitivity](../results/real/latency.svg)

## Matched arithmetic and memory budgets

This is a frequency-weighted replay of [Microsoft Azure prompt lengths](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md). There are 8,819 code and 19,366 conversation requests. Every request is weighted equally in the pooled column. Speedup is the sum of baseline cycles divided by the sum of linked cycles. A ratio above one favors linked.

| Schedule | Four lanes, ms | Ratio to linked 4 | Eight lanes, ms | Ratio to linked 8 |
|---|---:|---:|---:|---:|
| Dense materialized | 91.390 | 16.794× | 91.689 | 13.742× |
| Causal unfused | 50.876 | 9.349× | 49.223 | 7.377× |
| Optimistic packed unfused lower bound | 10.970 | 2.016× | 10.970 | 1.644× |
| Fused tiled, sequential KV loads | 6.440 | 1.183× | 6.185 | 0.927× |
| Fused tiled, KV cached and loads overlapped | 5.202 | 0.956× | **5.137** | 0.770× |
| Linked KV-stationary, spill | **5.442** | 1.000× | 6.672 | 1.000× |

The unfused schedules materialize scores and weights. Their traffic assumptions matter. A favorable lower bound that assumes perfect packing and free reduction work compresses the apparent four-lane advantage from 9.35× to 2.02×. At four lanes, cached tiling wins on every request. At eight lanes, linked wins on 12,731 short requests but loses enough time on the long ones to trail in aggregate.

| Service | Linked 4, ms | Linked 8, ms | Cached 4, ms | Cached 8, ms | Linked 4 vs dense 4 | Linked 4 vs causal 4 |
|---|---:|---:|---:|---:|---:|---:|
| Code | 9.461 | 12.376 | 9.150 | 9.109 | 18.15× | 9.87× |
| Conversation | 3.611 | 4.075 | 3.405 | 3.328 | 15.17× | 8.73× |

Results use 32 query heads sharing one KV head, d = 128, a 5 ns clock, 8 MiB shared scratch, 512 B/cycle of aggregate external bandwidth with burst and row costs, and an illustrative 580 mm² budget. Mapped cell and macro areas allow 327 or 197 columns before routing and integration costs. The stored state of the edge column is unavailable to the query-resident competitor, so it uses 326 or 196. All workloads fit the proposed KV cache. A request of 14,050 tokens needs 7,193,600 KV bytes. Re-evaluate for larger contexts.

The [trace study](real-workloads.md) documents the baseline mappings, memory model and quantiles. The linked projection uses a serial online recurrence and the initiation intervals of the [linked PE](sram.md). The correction was built and routed in a separate single-row PE. **The array projections exclude block-merge hardware, final division, system integration, clock distribution and placement overhead.** The simulator uses service demand from real requests. It provides no evidence of end-to-end Azure timing, GPU FlashAttention speedup or the performance of a fabricated chip.

## Why wider helps the PE and hurts the linked array

A 2,048-key corrected row drops from 244,536 to 154,424 cycles with eight lanes, a 1.58× throughput gain at equal frequency. In a fixed budget fewer columns fit, so additional passes move more partial state. Mean linked traffic rises from 213.0 MB to 351.5 MB per request. Cached tiling transfers 24.2 MB and gains slightly from the extra lanes. The best linked result uses 4 lanes, the best cached one uses 8.

The [broadcast sensitivity](../results/real/broadcast.csv) charges the cached baseline an extra cost for each streamed key shared by a whole block of parallel queries. Pooled, 5.22 extra **exposed** clocks per key erase its advantage over linked 4. The thresholds are 3.25 for code and 7.95 for conversation. A longer pipelined path can still deliver a beat each clock. Its startup delay should be charged once per prefix if fully hidden thereafter. For a uniform slowdown of the cached schedule instead, a 5.60% frequency drop erases the pooled margin under a constant cycles model.

I also tested whether hardware that switches between the two mappings is worthwhile. With the same eight-lane resources, instantaneous switching and no broadcast penalty, a perfect per-length choice saves at most **0.398%** of cached latency. A threshold learned on code selects linked through 1,065 tokens and saves 0.591% on conversation. The reverse test learns 1,069 tokens and saves 0.167% on code. See the [held-out tests and extra-stall sweeps](../results/real/hybrid.csv). This upper bound applies only to these two schedules and workload distributions.

## Original raw figures

The older sweep uses 64 heads, 512 B/cycle, 16 lower MACs per PE, zero merge extensions and an archived 64 × 64 tiled reference skipping future tiles. It omits separate softmax service and assumes all carried state is resident. The table reproduces the [archived input](../results/data/reuse_full_sweep.csv), including its resource imbalance.

| Tokens | 1 pass | 2 passes | 4 passes | 8 passes | 16 passes |
|---:|---:|---:|---:|---:|---:|
| 512 | 18.54× | 14.88× | 10.66× | 6.80× | 3.95× |
| 1,024 | 35.03× | 28.10× | 20.14× | 12.86× | 7.46× |
| 2,048 | 67.99× | 54.56× | 39.10× | 24.96× | 14.49× |
| 4,096 | 133.92× | 107.46× | 77.03× | 49.17× | 28.54× |
| 8,192 | 265.78× | 213.28× | 152.88× | 97.60× | 56.64× |

At four passes and 8,192 tokens the archived comparison is 141,524,352 / 925,738 cycles. The lower MAC count is 512× larger, giving 0.299× on a per-lower-MAC basis. The archived byte counter assumes two-byte state, giving 97.5 MiB. Carrying 6,144 surviving queries with 64 heads and 130 FP32 words per head requires [195 MiB](README.md). Do not cite 152.88× as a matched-resource result.

## What the implementation establishes

1. [Block correction](blockwise.md) reduces tiny-weight error 71.2× and rising-maximum error 4.56×. It leaves adversarial dot-product cancellation unresolved. In the four-lane cancellation fixture all 128 components still exceed tolerance, with maximum error 0.0442.
2. [Single-port SRAM](sram.md) cuts the estimated area of the linked PE by 43.2% and 28.5%. In the [standalone corrected PE](combined-map.md), SRAM cuts area 44.2% and 33.3% relative to the same algorithm with register storage. Against the serial SRAM baseline, correction itself costs 51.5% and 29.6% more area and 3.78% and 6.12% more steady-state cycles.
3. [FPGA placement and routing](fpga.md) covers complete row PEs and isolated broadcasts. The 45 nm cell results are pre-layout estimates using synthetic macro abstracts. The multi-column accelerator still needs physical implementation.
4. [Measured CPU timings and Icarus simulations](activations.md) use first-layer SantaCoder projections from two real code files. These tests cover different evidence from trace replay. They use 16 heads and the model’s native 2,048-token limit.

## Paper decision

The credible result is a measured cost and precision tradeoff with a falsifiable broadcast threshold. The present evidence does not support a general throughput advantage over well-cached tiled attention. For a stronger claim, implement both complete dataflows with the same correction policy, SRAM ports, local fanout and output normalization. Route a common multi-head tile with the same timing and utilization constraints. Measure unhidden KV stalls, energy per token, macro placement and maximum clock. Independently test a better dot-product reduction on cancellation inputs and activations from deeper layers. Finally replay longer contexts that force KV eviction and report the point where the winner changes, if there is one.

## Reproduce the comparison

Follow [the trace instructions](real-workloads.md) first. Then run these commands from the checkout. The [FPGA](fpga.md) and [activation](activations.md) reports provide their own commands.

```powershell
python -B analysis/speedups.py
python -B analysis/hybrid_bound.py
python -B analysis/plot_system.py
python -B -m unittest discover -s analysis -p 'check_*.py'
python -B analysis/package_system.py
```
