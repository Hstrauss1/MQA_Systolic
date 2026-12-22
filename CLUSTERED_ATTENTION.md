# Filling the causal triangle with alternating key streams

> Historical experiment, **not the target architecture**. See the [design report](report/report.tex) for the shared-head KV-stationary array.

*MQA Systolic research report · December 2026 · [Implementation](experimental/compact.md) · [Trace model](experimental/cluster-pipeline.md) · [Power model](experimental/power-frontier.md) · [Physical evidence](experimental/native-results.md) · [Mobile inference](experimental/mobile-inference.md)*

## Abstract

A causal query at position $q$ needs $q+1$ keys. If several columns start together and wait for the longest row before accepting new queries, short rows leave some columns idle. We assign rows so that the order in which columns finish one group is exactly the order in which they can accept the next stream of keys. Successive streams enter opposite ends of a line of processing elements. Each query retains its online softmax state locally and visits keys in increasing order.

For $N$ divisible by twice the column count $C$, this schedule attains the arithmetic work bound $N(N+1)/(2C)$ key slots. For other lengths we derive the exact number of unused positions. A four-column RTL implementation processes 16 tokens in 34 arithmetic slots and 4,170 total clocks. An aligned two-broadcast implementation needs 36 slots and 4,301 clocks. The two produce identical FP32 states on two SantaCoder activation windows.

At 32 heads, a model weighted by 28,185 production prompt lengths projects **3.6356 ms versus 3.7062 ms** for an attention layer under a common area allowance, 200 MHz clock ceiling and 120 W average power ceiling. At 90 W the throughput advantage falls to **0.16%** and changes sign under plausible cost perturbations. These results support a scheduling contribution. A general advantage in energy or silicon efficiency remains unproven.

## 1. How the question changed

The original [KV-stationary array](README.md#overview) held keys and values in columns and carried an evolving state across them. Splitting a long context into passes reduced the number of physical columns. The cost of moving that state becomes apparent once the numerator is a real 128-element FP32 vector per head. A competitive alternative keeps the query and its state local and moves the much more widely shared K and V operands. With 32 heads and FP16 payloads, a KV token occupies 512 bytes. One raw state across all heads occupies 16,640 bytes, including maxima and denominators.

The original 2.33% number described the overhead of folding one particular decode model. The [5.6% prefill gap](experimental/real-workloads.md) arose in an earlier comparison of the linked design with cached tiling. The [direct-read tile](experimental/direct.md) later beat rolling under one modeled power ceiling. These experiments use different workloads and baselines. The question here is more demanding. **Can one keep the causal array full when the competing design can already distribute two KV streams concurrently?**

### Relation to previous work

[Shazeer](https://arxiv.org/abs/1911.02150) introduced sharing a KV head across query heads. [Rabe and Staats](https://arxiv.org/abs/2112.05682) describe memory-efficient attention accumulation. [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691) establish tiled online attention and work partitioning. [FuseMax](https://arxiv.org/abs/2406.10491) and [SystolicAttention](https://arxiv.org/abs/2507.11331) make temporal reuse and fused attention on spatial hardware particularly relevant precedents.

Causal balancing itself also has clear precedent. [Striped Attention](https://arxiv.org/abs/2311.09431) redistributes token positions across devices. [Tenstorrent's FlashAttention report, §3.1.2](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/FlashAttention/FlashAttention.md) assigns each core complementary short and long query chunks. Pairing short and long rows alone would be a weak novelty claim.

An additional edge-hardware precedent is [CN122087250B](https://patents.google.com/patent/CN122087250B/en). It describes a hard-wired schedule over the lower triangle, a separate vector unit, and diagonal masking. Skipping upper-triangular blocks in a hard-wired controller is consequently another unsuitable headline. Here the specific question is how to deliver each successive valid key to the next available column without a tile barrier. This comparison addresses technical overlap only.

The narrower research claim is the combination of **stride-two query assignment, direction reversal at the exact next free slot, a single reusable bidirectional token store per boundary, and an explicit tail bound under ordered accumulation**. The references reviewed here do not establish priority for that combination. Independent comparison against further implementations, including flexible broadcast partitions, is still warranted.

The public inputs come from Azure and SantaCoder. This repository contributes the scheduling construction, implementation, arithmetic derivation, numerical tests and resulting comparisons. The [mobile study](experimental/mobile-inference.md) separately counts operations for two published model shapes. At 512 tokens on the smaller model, eliminating 2% of attention time would save about 0.06% of the time to first output under a uniform MAC-throughput assumption. That suggests measuring end-to-end cache reuse and memory cost before committing silicon to the scheduler.

## 2. A schedule with no gaps between waves

Let one column denote a query position with one PE per head. A key slot is the interval for processing one key across all participating heads. It spans 115 clocks with four arithmetic lanes per head (W4) and 71 with eight (W8) in the model. Softmax state consists of the running maximum $m$, denominator $\ell$ and numerator vector $u$. For a new scaled score $s$ and value vector $v$ the update is

$$
m'=\max(m,s),\qquad
\ell'=e^{m-m'}\ell+e^{s-m'},\qquad
u'=e^{m-m'}u+e^{s-m'}v.
$$

The first key initializes the state. The interface exports $(m,\ell,u)$ for subsequent normalization. All schedules compared here leave the division $u/\ell$ outside the timer.

For a middle group of $2C$ rows starting at index $a$, let $j=0,\ldots,C-1$ be the physical column and $S$ the start of the forward stream. Each column holds its query for $q+1$ consecutive slots.

| Stream | Query in column $j$ | First slot | End, exclusive |
|---|---:|---:|---:|
| Left to right | $a+2(C-1-j)$ | $S+j$ | $S+a+2C-1-j$ |
| Right to left | $a+1+2j$ | $S+a+2C-1-j$ | $S+2a+2C+1+j$ |

The offsets are respectively all the even and odd integers in the group. The forward end time decreases by one slot per column. That is precisely the arrival time of a stream entering from the right. After the reverse stream the end time increases by one per column, which allows another forward start. The slope of two in the query assignment follows from adding a row length to a start time of slope one and requiring an end time of slope negative one.

A prefix broadcast processes short ascending rows. The terminal forward wave uses $q=N-1-j$ so all columns finish together. A partial prefix either fills the front of a pair or runs as a separate broadcast, depending on tile parity. The [schedule generator](analysis/pipeline_cluster.py) gives the construction for arbitrary positive lengths.

![Four-column schedule for 16 tokens with a 34-slot alternating wave and a 36-slot aligned dual broadcast](experimental/causal-waves.svg)

*Arithmetic slots only. Each block labels a zero-based query and spans its causal prefix. The two lower broadcast groups have two columns each. Stripes show the eight unused column slots. Setup, transfer stalls and final extraction are timed separately.*

### Exact tail cost and a limit on further speedups

Write $T(n)=n(n+1)/2$ and $r=N\bmod 2C$. The number of idle column slots is

$$
I(N,C)=
\begin{cases}
Cr-T(r) & 0\le r\le C,\\
C(r+1)-T(r) & C< r<2C.
\end{cases}
$$

For $r\le C$ the residual ascending prefix takes $r$ slots. For $C<r<2C$ its first $r-C$ queries start together and the closing descending wave starts at slot one. The last row finishes at $r+1$. Extending either construction by $2C$ queries increases every column's occupied time by $2N+2C+1$ slots. This is exactly $(T(N+2C)-T(N))/C$. The middle pair has no internal gaps and the final descending wave absorbs the change of endpoint. Therefore the idle count depends only on the remainder. In particular $I=0$ when $2C$ divides $N$.

The schedule takes $(T(N)+I)/C$ slots. Any scheduler with one unsplit, ordered query chain per column needs at least $\max(N,\lceil T(N)/C\rceil)$ slots. We checked the formula against all 8,238 modeled width–length combinations. We also evaluated every smaller positive column count on each length. Within this construction, disabling columns never improved the slot count.

| Work-weighted quantity | W4, 354 columns | W8, 216 columns |
|---|---:|---:|
| Useful query–key positions per head | 60,505,671,906 | 60,505,671,906 |
| Scheduled arithmetic slots | 174,876,476 | 282,174,071 |
| Lower bound on slots | 172,405,111 | 280,663,877 |
| Useful fraction of column slots | 97.738% | 99.272% |
| Maximum remaining arithmetic time reduction | 1.413% | 0.535% |

This is an aggregate work ratio. It does not imply that every request is balanced or that the chip sustains 99% utilization. With the same I/O costs, even an ideal scheduler could cut at most 0.523% of total W8 latency by removing idle arithmetic slots. [Independent calculation](analysis/causal_bound.py) · [Detailed bounds](results/cluster/causal_bound.csv)

## 3. What the hardware actually did

At W4, the final dot product of the outgoing row releases its Q bank before its numerator is complete. The controller installs the next Q during that interval. While computing the first dot product of the new row it extracts the old state. The first key needs no previous numerator, so those reads do not collide. A blocked sink delays value updates. A boundary stores a whole KV token using two single-port SRAM stripes. Read and replacement can overlap in different stripes. Direction changes are checked at the token level.

We tested three implementations of that schedule and an aligned dual-broadcast control. All have four columns, four lanes, one query head, one KV head, dimension 128 and a common output stream. Dual uses two independent two-column groups. Each group has 36 slots, attaining the minimum for aligned two-row blocks since the eight block endpoints sum to 72.

| N=16 implementation | SRAM macros | Source reads | Relay reads | Relay writes | Clocks |
|---|---:|---:|---:|---:|---:|
| [Dual broadcast](results/cluster/dual16.csv) | 44 | 4,608 | 0 | 0 | 4,301 |
| [Bidirectional relay](results/cluster/compact.csv) | 50 | 2,752 | 5,568 | 5,568 | 4,170 |
| [Swapped banks](results/cluster/compact_swap.csv) | 50 | 2,752 | 5,568 | 3,840 | 4,170 |
| [Direct reads](results/cluster/compact_direct.csv) | 44 | 8,320 | 0 | 0 | 4,170 |

Reads and writes count 64-bit KV words. Local Q and state traffic is additional. The relay design takes 128 startup clocks, $34\times115$ key clocks and 132 drain clocks. Swapping the logical ownership of neighboring banks saves 31.0% of relay writes without changing the arithmetic. Direct reads use up to four distinct tokens at once. A selector spanning the whole cache is expensive at scale, so the large-array projection uses local links.

The input windows are positions 2,032–2,047 of two [SantaCoder activation fixtures](experimental/activations.md), with causal attention restarted at the window boundary. All four tops return the same 2,080 FP32 words per window after sorting by query index. Maximum absolute error after normalization against FP64 was $1.73\times10^{-8}$ or less. With a shared 16-byte input the comparison is 4,202 versus 4,347 clocks. Under one delayed and stalled stress case the order reverses to 4,863 versus 4,600. The [RTL report](experimental/compact.md) covers reset, short arrays and backpressure. The [long-context tests](experimental/long-numerics.md) limit any broader precision claim.

The [W8 turnover adapter](experimental/wide-turnover.md) emits the upper halves of the old numerator first, while incoming Q reads occupy the other two banks. It returns indexed beats for reconstruction. It sustained a 71-clock launch interval on unstalled tests. Across 40 completed jobs, 18,850 raw FP32 words matched the software arithmetic model. Six additional tests exercised reset. This validates the local bank interlock. Full-width sink arbitration and multi-column W8 routing remain open.

## 4. The workload experiment

We used [Microsoft's Azure LLM inference traces](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md), released under [CC BY](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/LICENSE), transformed into [prompt-length frequencies](results/real/lengths.csv). All 8,819 code and 19,366 conversation requests are represented by 4,119 distinct lengths. Each fixed machine is evaluated once per length and weighted by occurrence count. The traces provide lengths. They contain no measured latency or power for these designs.

The model uses one cold causal prefill layer, batch one, 32 query heads sharing one KV head, FP16 inputs and eventual output, FP32 state, an 8 MiB scratch at 256 B/clock, and a 512 B/clock external channel. It charges burst service, row openings, turns, the initial fill, finite Q and output FIFOs, stride-two addresses, and final drainage. Both move 16,896 external bytes per token. The output path assumes downstream division and narrowing keep pace. Queueing, batching, projections, decode, other layers and the energy of external DRAM are excluded. The [model details](experimental/cluster-pipeline.md) describe the bank and FIFO assumptions.

| Fixed configuration | Code ms | Conversation ms | Pooled ms |
|---|---:|---:|---:|
| W4 fused dual, 178 + 178 | 6.94573 | 2.34660 | 3.78565 |
| W4 alternating, 354 | 6.76599 | 2.28954 | 3.69021 |
| W8 fused dual, 109 + 108 | 6.87416 | 2.26355 | 3.70619 |
| W8 clustered pairs, 216 | 6.91064 | 2.27937 | 3.72848 |
| **W8 alternating, 216** | **6.76158** | **2.21207** | **3.63560** |

The additional position affordable by dual is included. Replacing the intervening drain between pairs saves 0.09288 ms compared with W8 clustered pairs. W8 alternating beats fused dual on 21,843 requests. The ratio of weighted times is 1.01942×, equivalent to a 1.9049% latency reduction. [Weighted results](results/cluster/pipeline_summary.csv) · [Per-length data](results/cluster/pipeline_lengths.csv)

For context, earlier [W8 materialized dense, causal blocked, and serial tiled models](results/real/speedups.csv) averaged 91.689, 49.223 and 6.185 ms, respectively. Dividing those times by 3.6356 ms gives **25.22×, 13.54× and 1.70×**. Those historical comparisons change storage, geometry and scheduling together. The 1.01942× comparison with fused dual isolates the competitive design question more closely. None of these ratios is an observed GPU speedup.

### A deliberately stronger competitor

We optimized the order of full contiguous blocks in the two broadcast lanes, allowing one short initial block, and gave the resulting schedule zero-cost transfers, launches and synchronization. The [exact block-order search](analysis/pipeline_cluster_sensitivity.py) minimizes the maximum lane load using the inversion count of the lane sequence. Small exhaustive searches check that reduction.

At 109 + 108 columns, even that optimistic dual family takes 3.64479 ms pooled. The alternating design including transfers is 0.25% faster by elapsed time. On conversation alone the idealized dual wins. Giving dual one more free position, 109 + 109, lowers its pooled arithmetic time to 3.62887 ms. This narrow result depends on the partition family and the area estimate. [Bound records](results/cluster/pipeline_bounds.csv)

### Bandwidth changes the winner

| External B/clock | W4 time saved vs W4 dual | W8 time saved vs W8 dual |
|---:|---:|---:|
| 512 | +2.521% | +1.905% |
| 320 | +2.157% | +1.137% |
| 256 | +1.922% | +0.198% |
| 224 | +1.728% | −0.486% |
| 128 | −0.917% | −3.736% |

At 256 B/clock the W4 wave takes 3.73446 ms, ahead of W8 wave at 3.76616 ms and the best dual at 3.77362 ms. A wider PE has fewer clocks in which to hide irregular transfers. In a separate time-varying experiment we sampled 48 frequency strata per service, covering 95 unique lengths. Alternating between 128 and 512 B/clock with a 65,536-clock period changed the W8 result from +0.612% to −0.247% when the starting phase shifted by half a period. [Full static sweep](results/cluster/pipeline_bandwidth.csv) · [Variable-bandwidth sample](results/cluster/pipeline_variable.csv)

## 5. What equal area and power mean

The system study budgets 580 mm² of mapped compute, steering and gates, including a 1% reserve, plus the same 76.775 mm² of estimated buffers on both sides. W8 dual consumes 579.592 mm² of that core allowance and the alternating design 579.857 mm². Physical whitespace and global wiring are additional. The model combines switching and clock costs from short gate replays, SRAM access counts, logic-area leakage and explicit relay costs. Power is averaged over the workload. For each ceiling, frequency is limited by the remaining dynamic power after leakage and a 200 MHz maximum.

| W8 configuration | Ceiling | Projected MHz | Average W | Mean ms | mJ/request |
|---|---:|---:|---:|---:|---:|
| Dual | 120 W | 200.00 | 105.64 | 3.70619 | 391.52 |
| Alternating | 120 W | 200.00 | 107.22 | 3.63560 | 389.82 |
| Dual | 90 W | 164.99 | 90.00 | 4.49264 | 404.34 |
| Alternating | 90 W | 162.10 | 90.00 | 4.48558 | 403.70 |

At 120 W both machines have unused power headroom. At 90 W both must slow down. The projected advantage of alternating is then only 0.157% in throughput. A 35% increase in assumed relay dynamic cost removes it. Halving idle register clocks on both sides can also reverse the ranking. The [5,376-case power sweep](results/cluster/frontier_sweep.csv) includes these sensitivities. A separate [exponential clock-gating proposal](experimental/power-frontier.md) could save more energy on both designs than the schedule change itself.

The physical study uses a different scale. Each one-head implementation uses the same 840 µm square core with a 6 ns target. The [matched tile comparisons](results/cluster/matched_tiles.csv) separate gate replay from routed vectorless power. One copy of each tile is evaluated at a common ceiling. We report actual cell area as well, since the competing design could use spare area differently. The [physical report](experimental/native-results.md) contains the run identifiers, routing status, slack, power and limitations.

For one head at 16 tokens, the best gate-replay result among the wave variants still trails dual. The direct wave needs 35.873 mW versus 34.476 mW at the target clock. At the smaller ceiling the estimated tile latencies are 26.315 and 25.806 µs, respectively. This **1.93% throughput loss** is why the schedule proof and energy claims need to be evaluated separately.

The four-head [direct](results/cluster/h4_direct.csv) and [dual](results/cluster/h4_dual.csv) RTLs also take 4,170 and 4,301 clocks. All 8,320 words per fixture agree. Each uses 80 macros. The Q and output interfaces are four times wider than the one-head versions. Under injected stalls direct takes 4,558 clocks and dual 4,479.

### Does sharing the read cost change the result?

The [four-head replays](results/cluster/energy_49864837987.csv) give a narrow **0.38% throughput lead** to direct read under the common gate-level cap. Each of the four columns now feeds four processing elements. The extra 3,712 KV word reads per window are shared across 544 useful head–key evaluations, up from 136 with one head. The extra reads per useful evaluation therefore fall from 27.29 to 6.82.

| Four heads, 16 tokens | Dual broadcast | Direct wave |
|---|---:|---:|
| Mapped area, µm² | 874,259 | 874,121 |
| Higher window power at 166.67 MHz, mW | 120.992 | 123.728 |
| Estimated MHz at 120.992 mW | 166.67 | 162.21 |
| Time per window at that cap, µs | 25.806 | 25.708 |

The lead is about 98 ns. With the dual estimate and direct leakage fixed, direct breaks even at 124.117 mW at the reference clock. Its margin is only **0.389 mW**. Routing, clock distribution or a different activity window could easily change the answer. The comparison uses the same synthesis tool within each pair. The one-head and four-head pairs used different builds, so the sign change alone cannot isolate head count as the cause. The next discriminating test is to route both four-head designs at a common footprint and replay the same activations with wire parasitics.

## 6. Interpretation and next experiments

The strongest result is a constructive way to eliminate idle arithmetic slots for aligned lengths while preserving increasing key order. The hardest part of turning that into a chip advantage is paying for distribution. A small tile amortizes each link over one head. In the 32-head projection many arithmetic units share each transferred KV token. Whether those long wires and their clock trees remain cheap enough is the central unresolved question.

1. **Measure amortization.** Route both machines at 1, 2, 4 and 8 heads per source with identical macros and constraints. Track energy per useful head-key and worst hold slack. Stop extrapolating the one-head calibration if the relay cost grows faster than head reuse.
2. **Close the output path.** Add the indexed W8 sink, normalization, rounding and a finite downstream queue. Replay the adverse bandwidth phases on both implementations. The W8 margin at 512 B/clock is only about 1.41 exposed clocks per key slot.
3. **Challenge the baseline.** Permit arbitrary short broadcast blocks and unequal dynamic groupings. A rival within one extra column already changes the arithmetic comparison. Report any reversal.
4. **Require a physical result for a chip claim.** Use extracted switching under the same real activations, hold-clean timing across corners, multiple placement seeds, and characterized SRAM. Report the distribution of differences under matched caps.

A paper can defend the schedule, its exact tail cost and the conditions that reverse its benefit. A claim of a broadly faster accelerator requires the additional measurements above.

## Reproduction

Start from a checkout with Python and NumPy. The [length verification script](analysis/real_trace.py) checks the included frequency table offline. To verify the two original SHA-256 hashes, run it with the download option described in the [workload report](experimental/real-workloads.md).

~~~powershell
python -B analysis/real_trace.py --verify-only
python -B analysis/pipeline_cluster.py
python -B analysis/pipeline_cluster_sensitivity.py
python -B analysis/causal_bound.py
python -B analysis/power_frontier.py --replay
python -B analysis/cluster_comparison.py
python -B analysis/plot_causal_waves.py
python -B -m unittest discover -s analysis -p "check_*.py"
python -B -m unittest discover -s analysis -p "*_checks.py"
~~~

See [bandwidth reproduction](experimental/cluster-pipeline.md), [array RTL and activation checks](experimental/compact.md), [W8 adapter tests](experimental/wide-turnover.md) and the [native workflow](.github/workflows/attention-asic.yml) for the deeper runs. The checked-in tables preserve the measurements independently of temporary CI artifacts.
