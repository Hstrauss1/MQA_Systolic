# Two independent KV broadcasts on one cache

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The strongest tested dual-broadcast baseline finishes the eight-token job in **1,311 clocks** with independent inputs, **1,343** with a shared 16-byte input channel and **1,567** with a serialized fill. The [fused clustered implementation](../results/cluster/rtl_fused.csv) finishes the corresponding cases 16 clocks earlier. At this size that is a 1.0–1.2% throughput advantage at the same clock. A modest frequency difference could change the ranking.

## Measured cycle counts

Both [the basic design](rtl/cached_dual.v) and [the fused design](rtl/dual_fused.v) accept one KV beat (four binary16 K and four binary16 V elements) and one Q beat (four binary16 elements) per cycle. They have one output channel. Timing starts with the first fill beat and ends with the last output handshake. All rows include 256 KV beats, 256 Q beats and 264 output beats. The two recorded SantaCoder inputs took the same number of cycles.

| Input policy | [Dual](../results/cluster/dual_rtl.csv) | [Dual fused](../results/cluster/dual_rtl_fused.csv) | [Cluster overlap](../results/cluster/rtl_overlap.csv) | [Cluster fused](../results/cluster/rtl_fused.csv) |
|---|---:|---:|---:|---:|
| Separate KV and Q ports, peak 24 B/cycle | 1,345 | 1,311 | 1,410 | 1,295 |
| Shared input, KV token 0 then Q priority | 1,390 | 1,357 | 1,442 | 1,327 |
| Shared input, earlier KV token 1 | 1,377 | 1,343 | — | — |
| Complete KV fill before the first Q | 1,601 | 1,567 | 1,666 | 1,551 |

The shared tests grant at most one input port each cycle. Q occupies only 8 bytes of a grant and no second Q fits through that port. With unconditional Q priority, five Q vectors go before KV token 1, delaying its first prime until cycle 224. Giving that token priority after the first four Q vectors avoids this delay. The 16-cycle comparison uses each schedule's faster tested bus policy. With identical Q priority, the gap on the shared channel is 30 clocks. Input arbitration here is in the source driving the RTL. There is no additional DMA controller in the mapped arrays.

### Critical path through the schedule

Each of four PEs owns one query at a time. A pair runs as many keys as its longer causal prefix. For fixed pairs of queries, sorting the lengths 1 through 8 and pairing neighbors minimizes the sum of pair maxima. The smallest four possible ordered maxima are at least 2, 4, 6 and 8, since the first j pairs contain 2j distinct lengths. The implementation distributes their sum of 20 equally over two independent groups.

| Group | First rows | Then rows | KV indices in order | First launch, independent dual / fused |
|---|---|---|---|---|
| A | 0, 1 | 6, 7 | 0, 1, 0, 1, 2, 3, 4, 5, 6, 7 | 65 / 64 |
| B | 2, 3 | 4, 5 | 0, 1, 2, 3, 0, 1, 2, 3, 4, 5 | 129 / 128 |

Each group issues ten 115-clock key operations. There are 36 useful PE-key updates and four masked opportunities. A masked PE receives no arithmetic launch. The host supplies Q in the order 0, 1, 2, 3, 6, 7, 4, 5 and receives rows tagged 0, 1, 2, 3, 6, 4, 7, 5. External reordering is assumed to use the tags. Its storage and latency are outside this experiment.

- The basic design loads four initial Q vectors in 128 cycles. Group A begins while B is still loading. The last group takes one prime, ten key operations, a 33-cycle drain at its row change, and a 33-cycle drain after the final key. The total is `128 + 1 + 10 × 115 + 33 + 33 = 1,345`. The 256-cycle KV fill proceeds concurrently and stays ahead of the requests.
- Fused primes the first read on the last incoming Q beat. During the row change it drains the previous state while computing the successor's first dot product. This leaves `128 + 10 × 115 + 33 = 1,311`. The groups finish 64 clocks apart, so the output channel drains the penultimate row before the last group completes. Under the serial policy the same paths start 256 clocks later.
- With independent inputs, 192 KV and Q beats are accepted simultaneously. The basic and fused groups are simultaneously occupied for 1,053 and 1,086 cycles respectively. Both groups consume K or V in 281 and 304 of those cycles. Two K reads or two V reads occur together on 2 and 0 cycles respectively in these unstalled runs. The actual controllers support simultaneous reads of distinct tokens under stalls. The CSV records them separately from cycles when both groups are doing arithmetic.

## Storage, ports and backpressure

Each token has a 32 × 64 synchronous single-port bank for K and another for V. Each PE uses one Q and two U banks. Both tops thus use **28 banks**, with 16 for the single KV copy and 12 for PE state. The two independent selectors and return registers are real logic in each top. There are 1,280 KV word reads and 512 KV writes per unstalled job. State banks add 3,456 reads and 2,560 writes. Output stalls can require extra reads. The authors of a hardware comparison should price both these accesses and the additional selectors when comparing to a relay.

Every key must be completely filled before a prime. A can lead B by at most one slot. When the groups share either of their first two keys, B waits at least 64 clocks behind A. The K requests occupy launch offsets −1 through +30. V requests span offsets +46 through +108. An initial attempt to read the first V at +32 collided with the other group's late V requests. The corrected design delays that read to +46. All other allowed overlapping slots use distinct token numbers. The testbench checks each physical bank for every read/read and read/write conflict.

W=4 gives Q its own bank. The next Q can overwrite it once the previous row's last dot beat is consumed. In the fused version the [modified PE](rtl/cluster_fused_pe.v) holds the successor's first UV handshake while old output remains outstanding. A new row's first key does not read prior U. This permits the old U data and metadata to remain available through an arbitrary output stall. A forced 301-cycle output block caused 307 held UV group-cycles in the independent random test, with all returned state unchanged. W=8 packs Q into banks that also hold U, so this argument cannot be used directly for that width.

## Reproduction and limits

Run these from the repository root with Python, NumPy and Icarus. The Windows standalone compiler stages accept `--windows-library ../mqa-systolic-review/iverilog/Library` on either command.

```sh
python experimental/rtl/check_dual.py
python experimental/rtl/check_dual.py --fused
```

[The checker](rtl/check_dual.py) needs the existing activation NPZs, [paired SantaCoder hashes](../results/asic/rtl_pair.csv) and [synthetic hashes](../results/cached/paired.csv). It checks every binary32 state word against the software recurrence, compares raw and normalized outputs to dense FP64 attention, and compares the 1,040-word job digest to the other RTL. [The testbench](rtl/tb_cached_dual.sv) checks the requested Q index, token beats, launches, PE masks, output order, stall stability, counts, aborts and single-port use. Each top has 22 complete cases and six interrupted jobs. The largest normalized absolute error was 1.58 × 10⁻⁷ across synthetic and real inputs and 4.19 × 10⁻⁹ on the two recorded inputs.

The [dual](../results/asic/rtl_dual.csv) and [fused](../results/asic/rtl_dual_fused.csv) summaries cover the last eight tokens of head 0 in each 2,048-token source. Their input-only VCDs in `results/asic` use stems `dual`, `dual_serial`, `dual_fused` and `dual_fused_serial` followed by `_baseline.vcd` or `_reuse.vcd`. The scope is `tb_cached_dual.dut`. The 6 ns simulation clock is a stimulus convention. No timing closure follows from these cycle counts.

Use `cached_dual` with `cached_pe.v`, or `dual_fused` with `cluster_fused_pe.v`. Both need the common arithmetic sources and SRAM black box. The fixed shape is H=1, C=4, K=2, W=F=4 and N=8. The pair assignment proves a minimum grouped key count under that partitioning model. It does not establish a minimum end-to-end latency. In particular, a future design could forward the second arriving Q vector in each group directly to the first dot product while storing it. That would require coordinated Q and K stalls, a fresh port-conflict check and another mapped comparison. The tested 16-cycle margin is small enough to justify that experiment.
