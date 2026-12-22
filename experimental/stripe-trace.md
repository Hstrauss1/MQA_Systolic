# Eight-row striped and tiled prefill over the Azure traces

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

This is the SRAM-only estimate. The [full study](../STRIPED_ATTENTION.md) adds register gating, busy-cycle power, transfer energy and enlarged tiled caches.

At a shared 2.667 GB/s and **15 mW**, the striped array with a shared
scalar unit (lean4) projects to **1.219× throughput** and **18.0% less
energy** than the fastest modeled two-column cached configuration. The
original striped array (stripe4) reaches 0.818×. Both execute the same
schedule. Lean4 lowers the cost per clock enough to run at an estimated
79.09 MHz versus stripe4's 53.04 MHz. At the uncapped 166.67 MHz reference,
both reach 1.283× the throughput of two independently scheduled cached tiles.

These are aggregate service-rate projections for one head, two physical
columns and 128-dimensional FP16 inputs with FP32 state. They cover causal
prefill in one attention layer. Fitting whole Azure prompts requires
extending the fixed-length RTL with paging. Only 44 of 28,185 requests
even fit within eight rows. No claims about end-to-end serving latency,
fabric timing closure, silicon power or the actual Azure model follow.
The 15 mW limit covers one attention engine configuration only. It excludes
memory outside the tile, projections, MLPs and other heads. The calculation
starts with SRAM clock gating alone. Additional DFF gating is a separate
[power study](stripe-low-power.md).

## What the hardware records establish

The [41 direct-K records](../results/stationary/wave_stripe4.csv) match
their circulating-K counterparts in **every field except K reads**,
including elapsed clocks, stalls and output hashes. The 64-bit word
for key `k`, beat `j` lives at bank `2*floor(j/8)+(k mod 2)`, address
`8*floor(k/2)+(j mod 8)` within an eight-key page. Four launches spaced
32 clocks apart visit different bank pairs. Direct access removes K
circulation while raising N8 K reads from 256 to 1,280. It saves zero
clocks at this geometry. The [lean4 records](../results/stationary/wave_lean4.csv)
match all 41 stripe4 records, including state digests, cycle counts and
access totals. The [retimed datapath](rtl/lean_upper.v) reuses one scalar
pipeline for the two scores and sends the first vector result directly
into the second vector unit.

| H1 N8 RTL, ready ports | Clocks | 64-bit SRAM reads | Writes | Gated area in µm² | Gated power proxy, mW |
|---|---:|---:|---:|---:|---:|
| Cached W4 | 3,080 | 4,736 | 3,072 | 139,462 | 15.019 |
| Rolling W4 | 2,849 | 4,736 | 3,072 | 140,602 | 15.313 |
| Stripe4 L4 W4 with query streaming | 1,408 | 4,352 | 2,048 | 277,436 | 31.756 |
| Lean4 L4 W4 with shared scalar unit | 1,408 | 4,352 | 2,048 | 235,294 | 24.637 |

Clocks are from simulation. Area and power use the mapped
[stripe4](../results/stationary/stripe4_power.csv),
[lean4](../results/stationary/lean4_power.csv) and
[tiled](../results/asic/gated_power.csv) estimates for the reuse input,
30 ps slew and zero incremental clock-gate load. N8 stripe4 takes 1,632
clocks with bulk Q loading. Starting after the first Q saves 224 clocks.
The 15 mW model favors rolling for this small isolated case. At the
16-byte rate its projected time is 17.57 µs versus 17.80 µs for lean4
and 26.55 µs for stripe4. Short jobs leave little work over which to
amortize the initial pipeline fill and final drain.

## Full trace results

The model covers all 40,421,844 context tokens in the
[Microsoft Azure LLM inference traces](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md)
at revision `77ed9f007086c68a9780a2091a1259523fef508d`, used under
[CC BY](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/LICENSE).
The inputs are the [code](https://raw.githubusercontent.com/Azure/AzurePublicDataset/77ed9f007086c68a9780a2091a1259523fef508d/data/AzureLLMInferenceTrace_code.csv)
file with 8,819 requests and 18,059,974 tokens, and
[conversation](https://raw.githubusercontent.com/Azure/AzurePublicDataset/77ed9f007086c68a9780a2091a1259523fef508d/data/AzureLLMInferenceTrace_conv.csv)
with 19,366 requests and 22,361,870 tokens. Both originals matched their
[recorded SHA-256 digests](real-workloads.md#verified-workload).
Their timestamps are dated 16 November 2023. The derived
[histogram](../results/real/lengths.csv) contains 4,119 distinct lengths
from 2 to 14,050. Only `ContextTokens`, trace name and zero-based source
row are retained as inputs. The model discards time and generated lengths.
The output weights every request equally when summing its clocks, then
divides aggregate service times. The chosen tiled machine is fixed for the
entire trace at each power and bandwidth setting.

| Shared GB/s | Both uncapped | Stripe4 at 15 mW | Lean4 at 15 mW | Fastest two-column control at 15 mW |
|---:|---:|---:|---:|---|
| 0.167 | 3.077 | 2.088 | 2.472 | Two cached |
| 0.333 | 2.520 | 1.419 | 1.799 | Cached |
| 0.500 | 2.136 | 1.074 | 1.418 | Two cached |
| 0.542 | 2.058 | 1.015 | 1.349 | Rolling |
| 0.563 | 2.020 | 0.985 | 1.314 | Rolling |
| 0.667 | 1.851 | 0.867 | 1.168 | Cached |
| 1.333 | 1.211 | 0.818 | 1.220 | Cached |
| 2.667 | 1.283 | 0.818 | 1.219 | Cached |

Ratios above one favor the indicated striped implementation. Stripe4's
15 mW crossing lies between the sampled
0.542 and 0.563 GB/s points under these assumptions. Integer row times
and static bandwidth partitioning can change which control wins. At
2.667 GB/s the 15 mW lean4 ratios are 1.220 for code and 1.219 for conversation.
Across all 18 input, slew and load settings the pooled ranges are
1.219–1.227 for lean4 and 0.818–0.821 for stripe4. These settings do not capture changes in utilization on long
prompts. N8 activity repeated across arbitrarily long requests is a proxy.

At the 16-byte rate each pooled striped workload takes 1,357,601,517,524
tile clocks. Uncapped two-cached work takes 3,484,194,233,840 tile clocks,
divided across two ideal continuously busy copies. Under 15 mW the single
cached control takes 3,482,893,521,904 clocks at 166.38 MHz. At this cap,
the entire trace costs 257.48 J for lean4 and 313.99 J for cached in the
one-head model. Logical interface traffic totals 3.914 TB for either striped array
and 15.464 TB for the controls. Traffic at that boundary may hit another
on-chip store. No external memory energy is included.

### Does it help short prompts?

A [per-length check](../results/stationary/stripe_trace_lengths.csv) at
15 mW and 2.667 GB/s allows the faster of one rolling and one plain cached
tile to be chosen separately for each request. Lean4 saves time for
27,943 of 28,185 modeled requests (99.14%). All 44 requests with at most
eight tokens lose. Every sampled length over 27 wins. This comparison
looks at one request at a time and excludes cross-request parallelism.

| Context length | Requests | Faster on lean4 | Sum of tiled times / sum of lean4 times |
|---:|---:|---:|---:|
| 1–8 | 44 | 0 | 0.856× |
| 9–16 | 135 | 18 | 0.919× |
| 17–32 | 197 | 116 | 1.028× |
| 33–64 | 303 | 303 | 1.118× |
| 65–128 | 645 | 645 | 1.168× |
| 129–256 | 2,696 | 2,696 | 1.191× |

### Scaling with ready ports, single tiles

| Tokens | Stripe clocks | Cached clocks | Rolling clocks | Stripe KV rows | Tiled KV rows |
|---:|---:|---:|---:|---:|---:|
| 8 | 1,408 | 3,080 | 2,849 | 8 | 8 |
| 16 | 4,248 | 9,584 | 9,089 | 24 | 34 |
| 128 | 194,368 | 487,040 | 482,849 | 1,088 | 3,786 |
| 2,048 | 47,100,928 | 120,838,400 | 120,770,849 | 263,168 | 1,043,466 |
| 14,050 | 2,209,856,138 | 5,677,050,281 | 5,676,586,664 | 12,344,682 | 49,315,510 |

Rows above eight use proposed controllers on the N8 storage geometry.
The larger fully resident RTL captures serve a different experiment.

## Finite storage and scheduling

**Both striped implementations** retain up to eight queries, eight FP32 states and eight KV
rows. The mapped design uses 40 single-port 32×64 SRAMs, comprising eight
each for K, Q and V and sixteen for the numerator. Scalars are separate.
Append one masked-away dummy row for each of the 14,208 odd lengths, partition from the end
into groups of eight, and visit each earlier KV page in full before the
diagonal page. Drain on every page transition. The controller needs
global causal indices, local bank addresses and state retention across
refills. These extensions have no measured control cost. Rounding each
prompt all the way up to a multiple of eight increases pooled clocks by
0.185% at 16 bytes per 6 ns.

Within a page, each query visits a key pair in one 32-clock launch slot.
Charge 184 clocks from the last launch to completion. For a turn with
`r` queries repeating, add `max(0,128-32*r)` to release the Q banks.
Keep the query index fixed during a missed launch and advance only at
the next slot. Only Q input for the first page of a group overlaps work.
All KV and state-output transfers are paid in full.

**Cached and rolling.** Each tile holds two query/state rows and eight KV
rows in 22 single-port SRAMs. Use a short initial query tile for odd
lengths. Fill the first eight keys once or fewer if the prompt is shorter.
For longer prefixes, pin six KV rows and alternate loads and reads in
the final two token slots. The first long prefix inherits keys 6 and 7.
Later long prefixes refresh these during the first six keys. Every key
uses 115 clocks, with simultaneous reads and writes confined to distinct
token banks. This optimistic control needs separate read/write addresses,
bank selection, flow control and a longer index. It charges zero area
and zero additional power for those changes. It requires no extra SRAM.
The first completed query in each full rolling pair can retire while its
last key runs, after KV prefetch has finished. At most 114 clocks of
output and replacement Q transfer fit there. Rolling primes the next
tile with the last Q beat. This overlap benefits short prompts most.

**Four-query controls** in the [sensitivity table](../results/stationary/stripe_trace_sensitivity.csv)
grant one shared KV broadcast over four distinct positions. The time bound takes the maximum of key arithmetic,
external transfer and KV input-port service with eight ideal cached KV rows.
It assumes perfect overlap, free steering and a 115-clock step per key.
The first case charges the power of two independent cached copies.
The second uses the [four-column rolling tile](rtl/cached_roll.v) with
239,350 µm² and 77.28 MHz under the cap. The time bound favors this
hypothetical controller by granting ideal cache replacement and no
boundary or priming penalty.

| Shared GB/s | Lean4 vs ideal two-tile broadcast | Lean4 vs ideal four-column rolling |
|---:|---:|---:|
| 0.333 | 1.199× | 0.898× |
| 0.500 | 1.417× | 1.029× |
| 2.667 | 1.807× | 1.313× |

All three rows assume 15 mW. At 0.333 GB/s a four-column broadcast
could erase the apparent lead over independent tiled controls. The bound
alone cannot establish whether such a schedule is implementable.

## Bandwidth and power assumptions

The area ceiling is twice the mapped cached tile, 278,923.572 µm².
One striped tile, one rolling tile or up to two cached tiles fit. Idle copies can
be powered off. For two active copies, divide bandwidth equally and
grant perfect request balancing. This models saturated throughput.
Queueing, arrival times and scheduling losses are outside the model.

Each shared link delivers `B` bytes per **6 ns**, even after throttling.
The cost of a row of `D` bytes is the greater of the native beat count
and `ceil(D*copies*fraction/B)` clocks. KV, Q and unnormalized FP32
state cost 512, 256 and 520 bytes with minima of 32, 32 and 33 clocks.
The last cost includes a separate 8-byte metadata beat. This rate model
assumes row buffering, no added round-trip delay and no DRAM penalties.
SRAM counters count useful 64-bit accesses and omit re-reading held output
words on stalls. Frequencies scale down from 166.667 MHz by
`min(1,(cap-leakage)/dynamic)`, holding leakage fixed and scaling dynamic
power linearly with frequency at fixed voltage. Power and energy use the
N8 whole-command average even while bandwidth-limited. At 15 mW, raising
only stripe4 dynamic power by 20% drops its 0.500 GB/s ratio to 0.937.
Lowering it by 20% at 2.667 GB/s raises its ratio to 1.022.
Raising only lean4 dynamic power by 20% reduces its 2.667 GB/s ratio
to 1.016 versus the fastest two-column schedule and 1.094 versus
ideal four-column rolling. At 0.5 GB/s the latter ratio falls to 0.910.
Long-prompt activity and port overhead therefore matter more than the
limited variation across the 18 SRAM gate estimates.

## Reproduction

From the repository root, run `python -B -S analysis/stripe_trace.py` and
`python -B -S analysis/check_stripe_trace.py`. Both use only the standard
library. The replay can recover lengths from the [compressed request table](../results/stationary/stripe_trace_requests.csv.gz)
when the original traces are absent. The order digest and frequency table
must match. The request table gives tile clocks for the main 16-byte
bandwidth setting. The [aggregate CSV](../results/stationary/stripe_trace.csv)
includes traffic, clocks, time, power and ratios. A zero cap denotes the
reference clock. If a complete `lean4_power.csv` is present, that candidate
is separately priced at its own power under the same L4 W4 schedule.
The tests enumerate page visits and bank conflicts, replay the two-slot
prefetch recurrence, check RTL counters, compare direct versus circulating
K, verify the bandwidth limits and sum the per-request artifact.
