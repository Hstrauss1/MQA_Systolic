# Clustered SRAM queues and overlapping paired attention

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The four-column, four-lane implementation processes eight tokens in **1,295 clocks** with independent Q and KV inputs. Restricting their combined input to one 16-byte transfer per clock gives **1,327 clocks**. Both counts include filling the cache, all arithmetic and extracting all state. They exclude host/DMA service and final division. The same 34 single-port SRAM macros support all three tops below.

| Top | What changes | Unstalled clocks on W4 / H1 / C4 / K2 / N8 / F4 |
|---|---|---:|
| [cached_cluster](rtl/cached_cluster.v) | Rotate local token banks in place and preserve the ordinary paired schedule | 1,667 |
| [cached_cluster_overlap](rtl/cached_cluster_overlap.v) | Fill later KV tokens while loading Q and computing | 1,410 |
| [cached_cluster_fused](rtl/cached_cluster_fused.v) | Also preload replacement Q and extract the old row during the new query's dot product | 1,295 |

W counts lanes, H heads, C query positions, K the maximum columns per cluster and F FP16 key/value pairs per input beat. All tops use the [paired interface](cached.md), including `q_index`, `out_index` and independent input valid/ready. The prompt is exactly N = 2C. The overlap and fused tops are specialized to the geometry in the table. K here denotes cluster size, independent of any final-drain permutation.

## Direct reads within a cluster

A full KV token has 128 FP16 keys and 128 FP16 values, or 64 words of 64 bits. The original pair supplies the latest token to column zero and forwards every older token one column per slot. The clustered version still requests only a prefix broadcast and at most one new wave token from the scratch cache per slot. Older tokens stay resident in local SRAM until their last consumer in that cluster uses them.

Column zero receives injection directly. The first group stores K−1 delayed tokens, and later groups store up to K each. A shorter last group is allowed. The write pointer selects the oldest resident. Each PE reads the token at a fixed distance from that pointer. Only the boundary value of a group enters the next group. The pointer advances once when the whole incoming token has been consumed. The final slot suppresses writes whose data would never be used. A reset or new command clears residency metadata.

Each token store uses the existing [cached_relay](rtl/cached_pair.v) even/odd beat stripes. On a simultaneous read and replacement, the PE consumes the old word, writes the new word at that address and reads the next old word from the opposite stripe. K and V occupy separate regions. Other resident stores read in place. The total number of distributed token stores remains C−1. Each costs two 32×64 macros at W4 or four at W8. All heads share those stores. The four-column K2 configuration has 16 cache macros, 12 PE-local macros, and six distributed macros.

For a pair of length N, the distributed reads in token records are `sum(N−j for j=1…C−1)`. The cluster writes are `sum(N−a for a in {1,K,2K,...} with a<C)`, counting each distinct a once. The comparison uses the original SRAM pair, including its final unused writes. These counts cover the distributed banks alone. The pointer and local routing have their own logic and switching costs.

### Measured SRAM operations

[Counter results](../results/cluster/rtl.csv) use 64-bit words and the same inputs on both tops. The testbench counts actual macro enable and write pins for the distributed stores and the clustered PE state. The source transfer counters count the selected full-width accesses. The table reports the unstalled random case for each configuration.

| W / H / C / K / N / F | Clocks on either top | Distributed reads on either | Link writes | Cluster writes | Fewer distributed writes |
|---|---:|---:|---:|---:|---:|
| 4 / 1 / 4 / 2 / 8 / 4 | 1,667 | 1,152 | 1,344 | 832 | 38.1% |
| 4 / 1 / 8 / 4 / 16 / 4 | 3,103 | 5,376 | 5,824 | 1,728 | 70.3% |
| 8 / 2 / 5 / 3 / 10 / 8 | 1,258 | 1,920 | 2,176 | 1,024 | 52.9% |
| 4 / 1 / 4 / 4 / 8 / 4 | 1,667 | 1,152 | 1,344 | 448 | 66.7% |

For the first row the source cache also has 768 reads and 512 writes, and local PE state has 3,456 reads and 2,560 writes. Including these operations, the savings are 512 of 9,792 macro operations, or 5.23%. Converting that fraction to a power estimate requires separate read, write, logic and clock energy estimates.

## Hiding startup on fixed, token-banked SRAM

Each W4 token occupies its own key and value macro. A write can overlap reads on other tokens. The fill counter marks a token readable only after its last accepted write. If the next slot needs an incomplete token the controller waits at a slot boundary. Each stream has a shared synchronous return register pair. The prime for K0 occurs on the last initial Q handshake when token zero is ready. There are no extra cache replicas. Hardware assertions check unfilled reads and 1RW collisions.

| Input discipline | Overlap | Fused | Assumptions |
|---|---:|---:|---|
| Independent | 1,410 | 1,295 | 16 B/clock KV and 8 B/clock Q, up to 24 B/clock combined |
| Shared 16 B | 1,442 | 1,327 | Supply KV token 0 first, then prioritize Q. Never accept both in one clock |
| KV first | 1,666 | 1,551 | Hold Q until all KV data has arrived. K0 priming still overlaps the last initial Q beat |

The shared case applies a driver-side grant policy. It assumes a separate output interface. The unused half of a Q beat is not repacked. In the independent case four initial queries take 128 clocks, with four KV tokens arriving over the same interval. The ordinary overlap schedule then needs ten 115-clock arithmetic slots and 132 clocks for the last four rows.

## Removing the turnover slot

For the fused top every column participates in all nine slots. At slot t, column j consumes prefix key t if t ≤ j. Otherwise it uses key t−1−j for query 7−j. Concurrent prefix and wave requests t and t−1 have opposite parity in the cache. The group receiving its first token for column a pushes on slots a through N−1. The number of distributed token writes is unchanged.

During slots 0 through 3, column t loads Q for query 7−t immediately after its final QK beat, using its separate W4 Q bank while the previous row's numerator is still being updated. A missing Q word defers the next slot. At the start of slot t+1, that column begins the new dot product and exposes the old maximum, denominator and numerator. The new row starts from an empty state. It cannot read the old numerator as its recurrence input.

[cluster_fused_pe.v](rtl/cluster_fused_pe.v) gates the UV handshake for all four columns until extraction finishes. This keeps the prior row intact even if the previous output takes longer than the available dot and normalization work. The synchronous relay and value registers hold beat zero when stalled. No extra row buffer is required. With continuous service the prior header and 32 numerator beats fit under the dot and normalization stages. The final four rows still drain serially. The independent count is `128 + 9×115 + 4×33 = 1,295`. Sharing a W8 Q bank with the numerator invalidates the W4 disjoint-bank argument. The fused top explicitly restricts the parameters.

## Reproduce the checks

Run from the repository root. Each checker accepts `--windows-library ../mqa-systolic-review/iverilog/Library` with the separate Windows Icarus bundle.

```powershell
python -B experimental/rtl/check_cluster.py
python -B experimental/rtl/check_cluster_overlap.py
python -B experimental/rtl/check_cluster_fused.py
```

The [side-by-side bench](rtl/tb_cluster.sv) drives the ordinary SRAM pair and clustered implementation in lockstep. It compares every handshake, slot, consumed K/V word, output tag and valid payload, including held outputs. Ten commands across the four configurations checked 15,600 raw FP32 words and 708 active head-key evaluations. Three further commands were reset at different phases. All states were bit-exact against the ordered FP32 model and the largest normalized absolute error against dense FP64 was 2.90×10⁻⁷ or less.

The [overlap](rtl/check_cluster_overlap.py) and [fused](rtl/check_cluster_fused.py) checks require the two local SantaCoder activation files under `results/activations/source` and the original [paired fingerprints](../results/asic/rtl_pair.csv). Each checks head zero at tokens 2040–2047 as an independent eight-token attention problem. Each activation window was tested under all three input disciplines and matched the original output digest. Maximum normalized absolute error was below 4.19×10⁻⁹ on those windows. These short activation fixtures do not evaluate full-context language modeling.

Each checker also runs three interrupted commands and three complete stress cases with deliberately late KV. The fused stress test holds a replacement Q and an output for longer than a slot. In the random case the 1,752 clocks comprised 1,295 unstalled clocks, 136 exposed IO waits, 177 phase waits and 144 stalled UV clocks. See the [overlap logs](../results/cluster/rtl_overlap.csv) and [fused logs](../results/cluster/rtl_fused.csv).

The independent-input runs emit six-nanosecond input VCDs under `results/asic` named `overlap_{baseline,reuse}.vcd` and `fused_{baseline,reuse}.vcd`. The matching [overlap](../results/asic/rtl_overlap.csv) and [fused](../results/asic/rtl_fused.csv) summaries are for replay against mapped logic. The six-nanosecond testbench period does not establish a routed clock.

For synthesis, use the arithmetic sources, `sram_blackbox.v`, `cached_pe.v`, `cached_store.v`, `cached_pair.v` and `cached_cluster.v`. Add `cached_cluster_overlap.v` for the overlap top. The fused top additionally requires `cluster_fused_pe.v` and `cached_cluster_fused.v`. The cluster window is in `cached_cluster.v` and the token-banked stream is in `cached_cluster_overlap.v`. The experiment has no integrated host reorder buffer, external DRAM timing or downstream normalization hardware.
