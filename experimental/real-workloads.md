# Causal MQA prefill at production prompt lengths

**The linked array beats the unfused projections on average. A competitive fused schedule wins overall.** With SRAM-backed processing elements, cached eight-lane tiling averages 9.11 ms versus 9.46 ms for the faster linked design on code, a 3.7% reduction. On conversation the corresponding figures are 3.33 and 3.61 ms, a 7.8% reduction. These are simulated attention-layer times. Only the input lengths and frequencies come from real inference services.

## Verified workload

Microsoft's [Azure LLM inference trace](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md) accompanies Patel et al., [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/), ISCA 2024. Credit to Microsoft Azure under [CC BY](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/LICENSE). The benchmark transforms the released CSVs into a frequency table of context lengths. Every row was checked for a timestamp and two integer token counts. No prompt content or customer identifiers are present. The README gives November 11, 2023, while the actual timestamp fields say November 16. The replay ignores time and output lengths.

| Service | Requests | Min | Median | p95 | Max | SHA-256 of original CSV |
|---|---:|---:|---:|---:|---:|---|
| [Code](https://raw.githubusercontent.com/Azure/AzurePublicDataset/77ed9f007086c68a9780a2091a1259523fef508d/data/AzureLLMInferenceTrace_code.csv) | 8,819 | 3 | 1,469 | 7,315 | 7,437 | `54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6` |
| [Conversation](https://raw.githubusercontent.com/Azure/AzurePublicDataset/77ed9f007086c68a9780a2091a1259523fef508d/data/AzureLLMInferenceTrace_conv.csv) | 19,366 | 2 | 1,020 | 4,083 | 14,050 | `2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8` |

All **28,185 requests** enter the averages. Each distinct length is replayed exactly once per hardware configuration, then weighted by its frequency. There are 4,119 distinct lengths across both samples. Each request starts cold at batch one. The experiment excludes shared prefixes, queueing, decode, other layers and model weights. Azure's actual hardware, model and response times cannot be inferred from these numbers.

## SRAM-backed comparison

The [mapped SRAM payloads](../results/sram/area.csv) allow 327 four-lane columns or 197 eight-lane columns within the illustrative 580 mm² budget, excluding the separate scratch and external interfaces. All four timing columns below use the complete request distributions. Entries show mean modeled milliseconds with the baseline time divided by linked time in parentheses. A ratio above one favors linked on the same geometry.

| Schedule | Code C4 | Code C8 | Conversation C4 | Conversation C8 |
|---|---:|---:|---:|---:|
| Traditional dense | 171.76 (18.15×) | 172.33 (13.92×) | 54.79 (15.17×) | 54.96 (13.49×) |
| Traditional causal blocks | 93.37 (9.87×) | 91.01 (7.35×) | 31.52 (8.73×) | 30.19 (7.41×) |
| Fused tiled, serial KV | 11.43 (1.21×) | 11.06 (0.89×) | 4.17 (1.15×) | 3.96 (0.97×) |
| Fused tiled, cached KV | 9.15 (0.97×) | 9.11 (0.74×) | 3.40 (0.94×) | 3.33 (0.82×) |
| Linked | 9.46 | 12.38 | 3.61 | 4.07 |
| Ideal packed unfused limit | 20.57 (2.17×) | 20.57 (1.66×) | 6.60 (1.83×) | 6.60 (1.62×) |
| Ideal fused PE limit | 7.11 (0.75×) | 7.29 (0.59×) | 2.25 (0.62×) | 2.31 (0.57×) |

Linked C4 has p95 times of 55.64 and 19.24 ms versus 54.82 and 18.65 ms for cached C8. The mean external traffic is 419.80 and 118.79 MB for linked C4 versus 34.60 and 19.51 MB for cached C8. These are [full weighted results](../results/real/sram_summary_512_0.csv) from [all lengths](../results/real/sram_per_length_512_0.csv) and the [linked replay](../results/real/sram_linked_512_0.csv).

**How much extra broadcast cost can cached tiling tolerate?** Divide the difference in total cycles by the number of broadcast key steps in the cached design. For cached C8 relative to linked C4 the break-even points are 3.25 exposed clocks per key on code and 7.95 on conversation. For cached C4 against linked C4 they are 4.63 and 9.11. This sensitivity assumes unchanged clock and area. A pipelined tree's fill latency paid once per block differs from a stall on every key. The [break-even analysis](../results/real/margins.csv) also provides the clock period that would erase each advantage if all modeled cycles stretched proportionally.

## Register-backed comparison

Each entry shows **mean milliseconds per request**, followed by the baseline time divided by linked time in parentheses. A ratio above one favors linked. C4 and C8 have 187 and 141 physical columns respectively. Comparisons within a column hold arithmetic and memory resources fixed. Across widths the same illustrative 580 mm² logic budget applies.

| Schedule | Code C4 | Code C8 | Conversation C4 | Conversation C8 |
|---|---:|---:|---:|---:|
| Traditional dense | 172.49 (11.54×) | 173.01 (10.05×) | 55.05 (10.36×) | 55.18 (9.88×) |
| Traditional causal blocks | 90.85 (6.08×) | 90.15 (5.24×) | 30.09 (5.66×) | 29.63 (5.31×) |
| Fused tiled, serial KV | 18.39 (1.23×) | 14.74 (0.86×) | 6.37 (1.20×) | 5.13 (0.92×) |
| Fused tiled, cached KV | 14.52 (0.97×) | 12.04 (0.70×) | 5.10 (0.96×) | 4.26 (0.76×) |
| Linked | 14.95 | 17.22 | 5.31 | 5.58 |
| Ideal packed unfused limit | 20.57 (1.38×) | 20.57 (1.19×) | 6.60 (1.24×) | 6.60 (1.18×) |
| Ideal fused PE limit | 12.44 (0.83×) | 10.19 (0.59×) | 3.94 (0.74×) | 3.23 (0.58×) |

For C4 the advantage over serial tiling disappears with KV caching and overlapping loads. For C8, even serial tiling wins on average. The C8 linked design still beats cached tiling on 1,866 code and 7,345 conversation requests. C4 beats cached tiling on none. C4 linked p95 latency is 92.05 and 30.58 ms, compared with 74.21 and 24.69 ms for cached C8. The latter transfers 34.60 and 19.51 MB per job on average versus 733.48 and 204.72 MB for linked C4.

### What is held constant

The [linked model](linked.md) supplies 32 query heads, one shared KV head, width 128, FP16 inputs and outputs, FP32 score and state math, 5 ns clock, 8 MiB scratch, sixteen 16-byte banks, and 512 B/cycle in each local interface direction. All schedules share a **single aggregate 512 B/cycle external bus** with 64-byte bursts, 64 KiB logical rows, 24-cycle row opens, eight-cycle direction changes and 40-cycle response latency. All compute the causal triangle. The common final divide and conversion are omitted while the FP16 result write is charged.

* **Linked** runs the existing event model with fixed depth, finite queues, row and bank conflicts, and serialized KV installation. Spill was fixed before evaluating the full distributions. It was fastest or tied at all 36 fast-link quantile points below. The active PE intervals are 115 and 71 cycles from small RTL runs. The large array remains a projection.
* **Query-resident alternatives** use only the C−1 columns with existing Q and accumulator storage. One column handles one query over all keys for each head. Place the short block first, so successive blocks ending at position h require prefixes of h keys. The query input and state extraction pass through the same port limits. Blocking DMA and local processing occur in sequence. DMA is additionally throttled to scratch bandwidth and the compute phase lasts at least as long as all its scratch accesses. These are conservative alternative schedules against a linked engine with overlapping DMA.
* **Traditional** computes QK, stores FP32 scores, reads them for stable softmax, writes FP32 exponentials and rereads them for the weighted sum. Row maxima are retained from QK, and denominators from softmax. This is the same deferred division convention as linked. Dense stores the square including masked entries. Causal blocks skip future keys, retaining the diagonal rectangle. For W lanes and d = 128, modeled QK costs d/W + W + 2 cycles per key, exponentiation one per key plus six per 128-key chunk, and weighted accumulation d/W + 1. This assumes repurposed multiply/add lanes, separate passes and 128-key scratch chunks. These phase rates are analytical.
* **Fused tiled** updates the online state without materialized scores, at the measured linked PE intervals. Serial mode stages each block's KV prefix again and adds d/W load cycles per key. Cached mode keeps all KV in scratch once, 7,193,600 bytes at the observed maximum. The remaining space stages query and result chunks. Two existing KV stores alternate as sources, so only the first key's load per block is exposed. Both alternatives need query feedback and a new KV broadcast network across the buffered columns. Their routing cost, achievable clock, and area have yet to be established. These experiments do not time a FlashAttention software implementation.
* **Limits** remove fill, traffic fragmentation and control. For P = T(T+1)/2 and one row of query bytes Q, the packed unfused limit assumes one DRAM round trip for each of two FP32 intermediates with independent phase barriers. Each matrix phase costs at least max(⌈Pd/(CW)⌉, ⌈(T(Q+256)+4HP)/B⌉) cycles and the middle phase at least ⌈8HP/B⌉. The fused PE limit is max(⌈P·interval/C⌉, ⌈T(2Q+512)/B⌉). Here H is 32 and B is external bytes per cycle. Neither limit is an executable schedule. The unfused limit assumes external materialization even for small prompts and excludes alternative precision formats.

## Bandwidth, scheduling and SRAM sensitivity

For each service take the exact nearest-rank lengths at the 5th, 10th, 25th, 50th, 75th, 90th, 95th, 99th and 100th percentiles. At each length give linked the minimum simulated cycles across spill, grouped replay and hybrid replay. Compare both implementations on the same column count. The alternate [mapped SRAM payload](../results/sram/area.csv) replaces each buffered PE's query and state register arrays with three or four SRAM macros and reuses the edge and KV estimates. The 8 MiB scratch budget remains separate.

Each row counts linked wins among **18 diagnostic points** per width, with no frequency weighting. The last column divides the sum of cached tiled cycles by the sum of best linked cycles. Long requests have a strong influence on this ratio. These rows do not estimate a workload average.

| Storage | Lanes | Columns | External B/cycle | Wins vs causal unfused | Wins vs serial tiled | Wins vs cached tiled | Cached / linked |
|---|---:|---:|---:|---:|---:|---:|---:|
| Registers | 4 | 187 | 512 | 18 | 14 | 0 | 0.976 |
| Registers | 8 | 141 | 512 | 18 | 7 | 4 | 0.659 |
| SRAM | 4 | 327 | 512 | 17 | 13 | 0 | 0.976 |
| SRAM | 8 | 197 | 512 | 18 | 8 | 5 | 0.679 |
| Registers | 4 | 187 | 128 | 18 | 6 | 2 | 0.672 |
| Registers | 8 | 141 | 128 | 18 | 6 | 6 | 0.565 |
| SRAM | 4 | 327 | 128 | 18 | 5 | 1 | 0.576 |
| SRAM | 8 | 197 | 128 | 18 | 8 | 5 | 0.567 |

At 128 B/cycle, grouped replay wins 23 of the 36 register points and 21 of the 36 SRAM points. The tighter fused competitor remains faster in aggregate. The four-lane fast-link gap is small enough that a slower broadcast or a larger physical footprint could reverse it. The next decisive test is to implement that feedback and broadcast path in RTL, map both designs, and recompare at matched post-route clock, area and power.

### Is the cached schedule compatible with single-port SRAM?

The [address and beat audit](../analysis/real_banks.py) reads the two pin traces from the [SRAM testbench](rtl/tb_sram_trace.sv). Across 13 no-stall slots per width, each PE reads 32 query and 64 accumulator words per slot. In the proposed mode, preload the query once and disable query writes during updates. Replace the incoming accumulator with the PE's own result at the existing write beat. Every accumulator address is read at least five cycles before its write, and every update is ready by that write. This preserves the one-access-per-bank rule. The existing prefetch registers and pending-write path suffice for this no-stall address schedule.

On drain, emit max and denominator in one cycle while requesting the first accumulator words. The registered macro outputs feed an output mux that streams two 64-bit words per head per cycle for 32 cycles, totaling 512 B/cycle. C4 uses the third bank plus the appropriate parity bank. C8 alternates pairs of banks. Each macro response is consumed immediately because idle cycles invalidate its output. The normalization stage would have to convert 128 values per cycle to write 256 B/cycle of FP16 results. That stage is omitted for all models.

K and V use separate storage from these per-PE SRAM banks. The modeled cached schedule streams a single interleaved key and value beat of 16 or 32 bytes per clock from the 256 B/cycle scratch into one KV store while the other drives the active key. A fill requires 32 or 16 beats, well within 115 or 71 clocks. This assumes first-read setup fits the launch window. The scratch stages Q before and O after the key loop. No extra full query, state or KV arrays are assumed. New muxes, feedback wiring, readout, masking, control and a high-fanout KV network remain design work. The [pin audit](../results/real/bank_audit.csv) establishes an access schedule only. No alternate full-array RTL timing, area, arbitrary-stall or numerical validation is implied.

## Reproduction

Run from the repository root with assertions enabled, after generating the [linked estimates and ports](linked.md) and, for the optional SRAM run, both `results/sram/s{4,8}_estimate.csv` files. The bank audit also needs the pin traces generated by [sram_cost.py](rtl/sram_cost.py). The first command downloads only missing Azure files and verifies the pinned digests before replay. All replay scripts use the Python standard library and existing analysis modules.

```powershell
python -B analysis/real_trace.py --download --jobs 2
python -B analysis/real_attention.py
python -B analysis/real_sensitivity.py
python -B analysis/real_trace.py --sram --jobs 2
python -B analysis/real_attention.py --sram
python -B analysis/real_sensitivity.py --sram
python -B analysis/real_banks.py
python -B analysis/real_margin.py
python -B analysis/check_real.py
```

Inspect the [lengths](../results/real/lengths.csv), [linked events by length](../results/real/linked_512_0.csv), [all models by length](../results/real/per_length_512_0.csv), [weighted summaries](../results/real/summary_512_0.csv), and the [register](../results/real/quantiles.csv) and [SRAM](../results/real/quantiles_sram.csv) sensitivity rows. The checks expand the histogram to verify quantiles and means, validate schedule coverage and traffic identities, and compare a small online recurrence with stable dense softmax. The arithmetic check uses Python floating point. No activation tensors come from Azure.
