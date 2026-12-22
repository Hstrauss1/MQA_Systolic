# Continuous four-tile causal attention

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The continuous schedule saves **131 clocks out of 4,301** against two aligned broadcast groups on one 16-token window with independent inputs. All four implementations use one output stream and produce 2,080 identical FP32 words per fixture. The relay versions require six extra SRAM macros. The direct-read version keeps the same macro count as dual and requires more concurrent cache reads. Clock counts alone cannot establish a throughput, area, or energy win.

## Scope and schedule

`rtl/cached_compact.v` accepts exactly `N=4C`, with `C>=2`, four FP16 lanes, head dimension 128, and a common K and V for all H heads. A command presents its token count with start_valid. The top rejects a wrong count. It accepts ordered KV rows and requests Q rows by q_index. Each input takes 32 beats per row. A result carries its index, a header with the online maximum and denominator, and 32 numerator beats at 128 bits per head. The receiver must scatter by index and normalize the final vector. A stall holds output data and tags. Synchronous reset aborts the command.

For column j, use the following zero-based sequence. Each row q consumes keys 0 through q consecutively and in order.

| Phase | Query | First slot | Source |
|---|---:|---:|---|
| Prefix | j | 0 | broadcast |
| First forward | 3C−2−2j | 1+j | left to right |
| Reverse | C+1+2j | 3C−j | right to left |
| Last forward | 4C−1−j | 4C+2+j | left to right |

The two middle phases partition [C,3C) by alternating query index. In each column, adding q+1 to any starting slot gives the next start, and the final exclusive end is 8C+2. This attains the work bound N(N+1)/(2C) slots for four full tiles. The bound assumes one key per position per slot, fixed PE arithmetic and available data. It excludes fill and drain. No claim follows about arbitrary lengths, deeper caches, or a complete accelerator.

At C=4, Q order is 0,1,2,3,10,8,6,4,11,9,7,5,15,14,13,12. Output order is 0,1,2,3,4,6,8,10,5,7,9,11,15,14,13,12. One Q bank per PE accepts its replacement after the last dot product beat. The prior row's 33-clock output overlaps the first dot product for the replacement. That new row has first=1, suppressing prior numerator reads. A blocked output delays all value updates until extraction finishes. At the end, four rows finish simultaneously and consume 132 clocks to extract.

## Physical memory contract

At C=4, H=1, the KV cache has 32 single-port 32×64 macros. Four PEs each use three more, one for Q and two for the FP32 numerator. Three links each use two, for **50 macros** total. The comparison design uses the same cache and PE storage for **44 macros**. These figures count macros at RTL elaboration and exclude flops, muxes, placement and wiring.

Two synchronized source streams read the following cache indices at slot t.

| Stream | Slot range inclusive | Token index |
|---|---:|---:|
| Prefix | 0 to C−1 | t |
| First forward | 1 to 3C−1 | t−1 |
| Reverse | 2C+1 to 5C | t−2C−1 |
| Last forward | 4C+2 to 8C+1 | t−4C−2 |

Only nine of 34 slots use two sources at C=4. A static two-way split fails here. Slots 1, 10 and 18 require token pairs {0,1}, {1,9} and {9,0}. Grouping by upper/lower half and token parity works. Overlapping prefix and forward indices differ by 1, first forward and reverse by 2C, and reverse and last forward by 2C+1. One read per group suffices. Each token has its own pair of macros so fill can proceed on a distinct, incomplete token. A denser physical cache would require a separate fill-conflict analysis.

Each neighboring link has room for a single KV token. Even and odd beats use separate 1RW macros, with K and V occupying disjoint halves of each. Reading one beat ahead uses the opposite bank while the old beat is being replaced. The send and receive windows are offset by one slot. Each direction reversal leaves one slot without a write. The generated `compact_slots.csv` records live and rightward links in bit masks, boundary 0 in the low bit. The peak is three live tokens. Simulation checks occupancy, direction, exact beat data, address conflicts and incomplete-token reads.

## Reducing relay writes

`rtl/cached_compact_swap.v` reuses the original compact_cache and pairs boundaries (0,1), (2,3), and so on. An odd tail keeps its original behavior. Within a pair, the assignment of physical banks to logical boundaries flips on each **slot**, including after any stalls. When a token continues across the inner column, the next receiver reads the same physical bank. Only traffic entering from either outer column needs a write. Either direction can change between phases. Simulation checks that a suppressed write has the expected incoming hop.

Boundary b forwards 7C−4−3b tokens right and C+2b+2 left. Ordinary links therefore write (C−1)(15C−2)/2 tokens. Pairing suppresses 8C−5−b writes for each even starting b, or p(8C−4−p) in total where p=floor((C−1)/2). At C=4 the unpaired boundary leaves **60 writes instead of 87 tokens**, a 31.0% reduction. At C=3 all boundaries pair and 24 of 43 writes remain. The formula tends to a 50% reduction at large C. The selection muxes and residual read traffic still cost energy.

## Direct-read control

`rtl/cached_compact_direct.v` keeps the schedule and replaces every relay with a selector per column. The 16 K and 16 V macros all use the same beat address for a given read, so requests for the same token multicast the returned word. Disjoint K and V phases allow a single 64-bit payload register and token selector per column. The current slot determines the selected token. A new slot is prefetched only after verifying the required fill progress.

This version has **44 macros**, with a peak of four simultaneous token reads. The only duplicate tokens occur during the initial broadcast. The 136 evaluations cause 130 KV token reads after coalescing, or 8,320 words. This equals the continuous design's sum of cache and relay reads, with all link writes removed. It also exceeds dual's 4,608 cache reads. Any energy advantage depends on the implemented selectors and arithmetic activity. Each column selects from N tokens and up to C different banks can be active at once. This small-scale control has O(NC) selector inputs. It does not establish that simultaneous remote reads remain practical at larger sizes.

## Matched baseline and results

`rtl/compact_dual16.v` fixes C=4, N=16, H=1 and runs two independent two-column broadcasts. For two-row groups that start together, the sum of required group lengths is minimal when consecutive rows are paired. The larger length of each sorted pair is then 2,4,…,16. Splitting this sum of 72 equally gives 36 slots for each group. A uses lengths 2,6,12,16 and B uses 4,8,10,14. A starts after 64 Q clocks and B after 128. The initial common K/V read trains are separated by at least 64 clocks and subsequent requests are staggered to keep A at most one slot ahead. Final extraction interleaves the last two pairs. This is a strong aligned two-row baseline. It does not cover every possible asynchronous or shared-cache schedule.

| Measured clocks including fill and drain | Dual | Continuous | Bank swap | Direct |
|---|---:|---:|---:|---:|
| Independent KV and Q ports | 4,301 | 4,170 | 4,170 | 4,170 |
| One 16-byte input bus with Q priority after first token | 4,347 | 4,202 | 4,202 | 4,202 |
| KV fully loaded before Q | 4,813 | 4,682 | 4,682 | 4,682 |
| Delayed KV, randomized stalls, long output and Q pause | 4,600 | 4,863 | 4,863 | 4,863 |

The independent-input totals are 128 + 36×115 + 33 for dual and 128 + 34×115 + 132 for each continuous design. The shared-input test grants one transfer per cycle and cannot pack two Q beats. Its arbitration is a test policy. The last row uses a fixed stress driver with handshake-dependent pauses. Global synchronization can erase the measured advantage, and that row is no estimate of production latency.

| 64-bit SRAM accesses per N=16 window | Dual | Continuous | Bank swap | Direct |
|---|---:|---:|---:|---:|
| KV cache reads | 4,608 | 2,752 | 2,752 | 8,320 |
| Link reads | 0 | 5,568 | 5,568 | 0 |
| Link writes | 0 | 5,568 | 3,840 | 0 |

These are cache and relay counts only. All variants also load 1,024 KV words and use local PE state. A reduction in shared-cache reads does not establish a reduction in total SRAM accesses.

## Four simultaneous query heads

The H=4 control uses `cached_compact_direct` unchanged with H=4 and a separate `compact_dual_h4` extending the same balanced dual16 control. Both instantiate 16 PEs and **80 macros**, comprising 48 for local PE data and 32 for the shared KV cache. Each KV beat feeds four distinct queries in a column. Dual shares each broadcast across up to two columns. Busy heads must agree on every accepted dot and value beat and the completion edge. Simulation checks those conditions.

The NPZ fixtures contain 16 real SantaCoder query heads over 2,048 positions with one shared pair of K and V sequences. This run uses heads 0–3, positions 2032–2047, with the same fresh-window mask as above. The top ports carry head 0 in the low bits. Independent K and V sides of the KV input carry 64 bits each under a common handshake. Q carries 256 bits. The output header carries four 32-bit maxima and four 32-bit denominators. Each following U beat carries 512 bits, grouped as four words per head. Per command the bench accepts 512 KV beats, 512 Q beats and 528 output beats, for 8,192 bytes of KV, 16,384 bytes of Q and 33,280 bytes of result data. These figures exclude control and tags.

| H=4, independent input ports | Direct | Dual |
|---|---:|---:|
| Measured clocks on either fixture | 4,170 | 4,301 |
| Random trial with stalls | 4,558 | 4,479 |
| Active head and key combinations | 544 | 544 |
| KV reads in 64-bit words | 8,320 | 4,608 |
| Ordered FP32 result words | 8,320 | 8,320 |

The query and output paths are four times as wide as at H=1. The KV read totals remain fixed, so the incremental 3,712 word reads of direct are shared over four heads. The direct and dual arrays match bitwise across all 8,320 result words in both fixtures. Head 0 also matches the corresponding single-head run. Maximum absolute normalized errors relative to FP64 are 1.72×10⁻⁸ on baseline and 1.18×10⁻⁸ on reuse. Equal cycle counts between the H=1 and H=4 configurations depend on the wider I/O. These checks do not predict energy, achievable clock rate or routability.

Run `python -B experimental/rtl/check_compact_h4.py --stress` after the H=1 runs. This uses temporary copies of the existing direct and dual testbenches with H=4, changing the dual top name as well. The primary files are `results/cluster/h4_direct.csv`, `h4_dual.csv`, and four per-fixture VCDs. Each SHA-256 covers [16, 4, 130] little-endian FP32 words in query, head and state order. With `--stress` two additional `h4_*_checks.csv` files include one fixed-seed random trial with independent stalls.

In that H=4 stress trial, dual completed 79 clocks earlier. The arrays again matched bitwise, with maximum normalized error 3.45×10⁻⁷. This trial injects random input gaps, output stalls and sustained Q and output holds. It uses a different driver mode from the H=1 delayed-KV stress case.

## Reproduction

Run from the repository root with Icarus and NumPy. Provide the activation fixtures in `results/activations/source/{baseline,reuse}.npz`. For the portable Windows binary append `--windows-library ../mqa-systolic-review/iverilog/Library` to each command.

```powershell
python -B experimental/rtl/check_compact.py
python -B experimental/rtl/check_compact_dual.py
python -B experimental/rtl/check_compact_swap.py
python -B experimental/rtl/check_compact_direct.py
```

The last three compare with the first run. The swap checker replaces only the DUT name in a temporary copy of the compact testbench. Each harness drives the two SantaCoder fixtures at positions 2032–2047, head 0, treated as a new causal window without prior KV. The exact checker uses the same FP32 operation order as the PE. A separate FP64 stable softmax checks raw state and normalized outputs. Maximum absolute normalized error was 1.72×10⁻⁸ for baseline and 1.10×10⁻⁸ for reuse. The labels identify two input tensors. They do not distinguish hardware variants.

Three reset cases interrupt fill, value updates and stalled extraction. Further controls exercise tied scores, a late maximum, missing KV and prolonged backpressure. Continuous, swap and direct also run C=3, H=2, N=12. The 6 ns simulation clock is a stimulus setting. Waveforms cover top-level input ports only.

Outputs in `results/cluster` include `compact.csv`, `dual16.csv`, `compact_swap.csv`, `compact_direct.csv`, their per-fixture VCDs, `compact_slots.csv`, and stress results in `compact_checks.csv`, `compact_dual_checks.csv`, `compact_swap_checks.csv`, `compact_direct_checks.csv`. Each hash covers little-endian FP32 words in increasing query then head order, with max, denominator and 128 numerator values per row. The four independent-input designs give identical hashes on each fixture.
