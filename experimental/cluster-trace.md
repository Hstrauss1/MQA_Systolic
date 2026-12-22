# Clustered KV queues versus two broadcasts

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

> Earlier experiment. See the [current synthesis and workload report](../CLUSTERED_ATTENTION.md) and [native routing evidence](native-results.md) for the later schedule and physical comparisons.

**The strongest tested fixed configuration is eight-lane dual broadcast.** Reclaiming one affordable column changes the sign of the result. The eight-lane cluster averages 3.72994 ms and dual averages 3.71625 ms. With earlier query replacement on both sides, the estimates are 3.72848 and 3.70619 ms. The four-lane cluster wins within its width on pooled latency. Clustering substantially reduces local writes compared with forwarding through every adjacent column. The dual design avoids these queues entirely.

These are **projected cold, single-request, single-layer causal prefill times**. The [two Azure files and hashes](real-workloads.md) supply context lengths. Each of 4,119 lengths is weighted by frequency across 8,819 code and 19,366 conversation jobs. Every hardware configuration and scheduling rule stays fixed over the full 28,185 requests. Neither generated-token decode nor batching enters the replay. No physical 32-head system or power measurement is implied.

## Timing with one turnover slot

W is the arithmetic lane count per head, C is the number of query positions and K is the cluster size. Both schedules use 32 query heads sharing one KV head, dimension 128, FP16 input and output, FP32 online state, and 115 or 71 clocks per active key at a nominal 5 ns. The state sink takes 33 clocks per query. As in the [earlier paired comparison](gap.md), final division is excluded. Equal-time K variants use the same C and key order.

| W | Fixed design | C | Code ms | Conversation ms | Pooled ms | Cluster wins |
|---|---|---:|---:|---:|---:|---:|
| 4 | Cluster K2, K4 or K8 | 354 | 6.89958 | 2.34841 | 3.77245 | 18,379 |
| 4 | Dual 178 + 178 | 356 | 6.95466 | 2.35113 | 3.79156 | |
| 8 | Cluster K2 or K4 | 216 | 6.91283 | 2.28050 | 3.72994 | 12,917 |
| 8 | Cluster K8 | 215 | 6.94562 | 2.29262 | 3.74853 | 9,615 |
| 8 | Dual 109 + 108 | 217 | 6.88821 | 2.27178 | 3.71625 | |

[Weighted totals](../results/cluster/trace_summary.csv) · [24,714 per-length records](../results/cluster/trace_lengths.csv) · [Timing and area sensitivity](../results/cluster/trace_sensitivity.csv)

The previous equal 108 + 108 partition with conservative DMA padding gives 3.73761 ms. The same padding with the additional column gives 3.72253 ms. The paired value with padding is 3.73412 ms. Thus the ordering changes even before refining the DMA. With equal 216 columns and the refined DMA, the cluster lead is only 0.036%. Equalizing the area allowance lets dual use 217.

## What actually moves

Schedule the shortest query tile first. An odd number of tiles starts with one ordinary broadcast. In each subsequent pair [a,b), [b,h), the first query in position j finishes after a+j+1 key slots. One slot drains the output and installs the next query. The descending query h−1−j then sees keys 0 through h−1−j in order. This takes a+h+2 slots per pair. Previously unoccupied positions can load descending queries in advance. A one-row initial tile has a turnover-only slot. All first and final partial tiles are included.

There are b+h scratch token reads in this pair. One source broadcasts the prefix, and the second injects the descending stream into column zero. A source relay prefetches h tokens by one slot for even a, forcing simultaneous source requests onto opposite parity banks. The one-pair RTL uses a simpler bit-1 mapping. The scalable replay charges the extra parity relay required by variable offsets.

Column zero consumes the injected token directly. The first queue has K−1 banks. Subsequent queues have K each, truncated at C. On each advance every resident is read, the last tap of a cluster feeds the next cluster and the oldest bank accepts its replacement. Read and write beats use opposite 1RW stripes. Count one transfer per 512-byte K+V record, equivalent to 64 accesses of 64 bits each. Across a pair,

- The C−1 local token banks receive **(C−1)h − C(C−1)/2 reads**.
- Writes total **Σ(h−j)** for j = 1,K,2K,… below C. The last discarded push is suppressed. A chain with the same suppression writes once per read. The raw chain RTL issues an additional C−1 writes per pair.
- The parity relay adds one read and one write for each prefetched token. It is counted separately. Each physical position serves all 32 heads.

The [small RTL table](../results/cluster/rtl.csv) measures 18 reads and 13 writes at C4 K2, and 84 reads and 27 writes at C8 K4, before the extra parity relay. Width 8 also exercises a shortened last queue at C5 K3. The replay assumes tap selection, next-cluster wiring and broadcast all fit the existing clock.

| Pooled mean per job at K4 | W4 | W8 |
|---|---:|---:|
| Central KV reads, cluster | 6,806 | 10,668 |
| Central KV reads, dual | 12,787 | 20,506 |
| Cluster queue reads | 1,185,196 | 1,139,401 |
| Cluster queue writes | 299,001 | 286,524 |
| Additional parity relay reads and writes, each | 2,075 | 3,033 |
| Local writes avoided relative to gated chain, including parity | 74.64% | 74.65% |
| Scratch MB, cluster including future Q staging | 11.44 | 14.65 |
| Scratch MB, dual | 7.28 | 11.23 |

The local transfer count is large even when scratch reads fall. KV SRAM activity is additional to identical per-head query/state work. Without state-sink backpressure the PE performs 96 64-bit reads per useful head-key including final extraction, plus 64 writes per head-key and 32 writes per head-query. The per-length CSV includes these and the separate KV read/write counts. Source tokens and queue tokens have different storage and wire costs. Multiplying their sum by one generic energy constant would ignore that difference.

## Resource and service assumptions

- The 580 mm² compute and steering allowance includes a common 5.8 mm² reserve. [Mapped per-head PE areas](../results/asic/unit/area.csv) are 50,363.186 and 82,604.628 µm². Both schedules pay four source buffers from the [W4](../results/linked/kv4_estimate.csv) and [W8](../results/linked/kv8_estimate.csv) estimates. The cluster pays one relay per position including the parity stage. The H32 incremental relay estimates are 6,324.999 and 12,439.325 µm² from the [W4](../results/asic/overlay.csv) and [W8](../results/asic/overlay8.csv) four-position overlays.
- Tap selectors use a **proxy**. A queue of depth d is charged 32·W·d·(d−1) MUX2_X1 equivalents at 1.862 µm² each, using the Nangate45 typical library. This covers a binary-mux equivalent for each output bit. The actual one-hot selector, routing, control replication and clock distribution can differ. Scratch, off-chip interfaces and physical whitespace are outside this compute allowance. The mapped inputs and reserve do not establish routed feasibility.
- Both designs receive a cold 8 MiB scratch, 256 B/clock scratch service, one 512 B/clock external channel, 512 B/clock local ports in each direction and two four-row FIFO slots per direction. External traffic is exactly n·16,896 bytes, once each for Q, KV and O. Output goes straight to a FIFO and DRAM. No intermediate output scratch is charged. DRAM uses 64-byte bursts, a 64 KiB row, 24-clock opens, eight-clock turns and 40-clock pipelined latency. These are synthetic service parameters.
- Cold KV fill and initial Q fill are serial. Two 128/W-clock token fills fit within one active interval. For a paired boundary with enough scratch, the final C reverse slots stage one future 8 KiB query each. They allow 128/W clocks for KV followed by 32 clocks of scratch writes. The model checks the turn, open, response and capacity deadlines and falls back to synchronous DMA if capacity runs out. Future Q staging counts both scratch writes and reads. It is distinct from the parity relay. Disabling it loses 1.07% at W4 and 2.22% at W8 against dual.
- The primary replay advances each rolling Q prefetch only as far as the preceding prefix allows. It overlaps the returning O batch with remaining reverse work up to the start of the next staging window. Dual retains the [original assignment order](../analysis/gap_dual.py), expands the first lane to the largest affordable width, then trims the earliest block to fit. Each lane's first Q response is aligned with its retirement diagonal, all DMA windows are serialized, and the two final diagonals can share one four-row FIFO. Two state extractions take 66 clocks, within either interval. Short tails and FIFO misses can delay the next interval. This is one fixed heuristic, with no proof of optimality.

## Break-even estimates

For weighted cluster and dual cycle totals P and D, the signed percentage of dual time saved is 100·(1−P/D). At identical clock the maximum cluster-to-dual average power ratio for equal energy is D/P. If all cycle costs scale with clock period, the cluster period for equal latency against a 5 ns dual is 5·D/P ns. The per-job files report these values by length. Pooled values assume a common power ratio across requests or ratios of total execution-time-weighted average powers.

| K4 comparison | W4 | W8 |
|---|---:|---:|
| Pooled time saved | +0.504% | −0.368% |
| Power headroom at equal energy | +0.506% | −0.367% |
| Break-even clock period | 5.02532 ns | 4.98164 ns |
| Spare clocks per active slot | +0.616 | −0.273 |
| Spare clocks per query tile | +828 | −388 |
| Additional area before losing a position | 2,986 µm²/column | 493 µm²/column |

At W8 K2 that area margin grows to 1,438 µm² per column at identical latency. At W8 K4, losing one position increases the deficit to 0.869%. Across common reserves of 0%, 0.5%, 1%, 2% and 5%, the W8 K4 cluster trails dual by 0.37–0.52%, while the W4 K4 cluster leads by 0.50–0.92%. These small margins deserve a full fabric and clock implementation before making a power or speed claim.

## Separate sensitivity with fused turnover

[Fused totals and counterfactuals](../results/cluster/trace_fused_summary.csv) · [8,238 length and width records](../results/cluster/trace_fused_lengths.csv)

The second query begins one slot earlier, at a+j+1. The last dot of the old query has already consumed Q. Load the new Q while the old U completes, then drain the old state during the new first dot, which needs no prior U. Odd bases now use the parity relay. Both streams can preprime while arithmetic runs. Dual can start the next block immediately after the last key and drain the old result during its first dot. The model overlaps return latency with next-lane prefix work, explicitly checks FIFO reuse and charges only the actual final extraction and DRAM time. A lane may wait on the shared service window. Only its last joint output drain can share service with the other lane.

The W4 implementation has a separate Q bank. At H1 C4 K2 with independent inputs the [fused cluster](../results/cluster/rtl_fused.csv) and [fused dual](../results/cluster/dual_rtl_fused.csv) take 1,295 and 1,311 clocks in small RTL. The workload projections retain cold serial initial fills on both sides. They use K4, whose geometry and elapsed cycles also apply to K2 in this area model.

**W8 turnover has isolated RTL evidence.** On a normal outgoing slot, Q reads use clocks 0–15, U0 reads at 17, Q replacement uses 18–33 and the next U read occurs at 36. On the incoming slot, read old U from banks 2/3 at 0–15 and banks 0/1 at 16–31 before the first U write at 39. The [one-head adapter](wide-turnover.md) implements labeled, reordered halves and a backpressure interlock. The [RTL records](../results/cluster/wide_turnover.csv) include one-key rows and delayed inputs and outputs. Integration across heads, FIFO reassembly, area and timing closure of the full W8 array remain unverified.

| Fused pooled runs | W4 | W8 |
|---|---:|---:|
| Cluster / dual ms | 3.77105 / 3.78565 | 3.72848 / 3.70619 |
| Cluster time saved on code / conversation | +0.695% / −0.030% | −0.531% / −0.699% |
| Cluster wins | 16,186 | 7,175 |
| Total cluster clocks | 21,257,389,407 | 21,017,424,727 |
| Total dual clocks | 21,339,727,155 | 20,891,817,012 |
| Equal-energy power headroom | +0.387% | −0.598% |
| Break-even period | 5.01937 ns | 4.97012 ns |
| Arithmetic-only power headroom | +3.966% | +2.700% |
| Power headroom without Q scratch staging | −1.172% | −2.393% |

Arithmetic-only uses paired key slots and the longer dual lane, excluding all transfer, launch and synchronization time. This diagnostic explains the reversal. W8 needs 20.034 billion cluster arithmetic clocks versus 20.575 billion dual clocks. The other work adds 983 million clocks to the cluster and 317 million to dual. Reducing the synchronized reverse-wave output drain is a more promising latency target than saving another local write. The fused summary's case-specific cycle and margin columns change per sensitivity. Its sum-prefixed fields always refer to the underlying measured-length replay counters.

## Reproduction and checks

Generate the [public input traces](real-workloads.md), mapped area CSVs above and optional small RTL tables first. Run at the project root with Python assertions enabled.

```powershell
python -B analysis/cluster_trace.py
python -B analysis/cluster_sensitivity.py
python -B analysis/cluster_fused.py
python -B analysis/cluster_checks.py -v
```

The checks replay each circular token bank with actual key identities and query order, independently enumerate a range of first/last tile lengths, check source parity, compare the equal-width padded replay to the original model, check dual lane occupancy and DMA windows, validate aggregate request counts and recompute weighted totals. The small RTL comparisons exercise read/write traffic, stalls and unstalled clocks. Large-scale links, controller implementation, exact clock closure, normalization, address mapping and energy still require hardware evidence.
