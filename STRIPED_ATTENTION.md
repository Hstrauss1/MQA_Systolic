# Can a striped systolic attention tile beat cached attention at 15 mW?

**The eight-token design has a credible conditional lead. The long-prompt result is still open.** At the 6 ns design target and a modeled 15 mW average, the new tile delivers **70.66 jobs/ms**, 19.5% ahead of the fastest tested cached control. Removing the common frequency ceiling lets a rolling control edge ahead by 1.4%. Across 28,185 real prompt lengths, replacing whole-job power with active-cycle estimates moves the result close to parity. The strongest paper would explain that crossover and verify it with a paged implementation.

[Original drawing](documentation/resources/mqa-designs/FinalOutVector.png) · [June report](report/report.pdf) · [Upper units](experimental/rtl/lean_upper.v) · [Array](experimental/rtl/wave_array.v) · [Physical runs](experimental/native-results.md) · [Related work](experimental/stripe-literature.md)

## What changed in the hardware

The two columns process successive pairs of keys. A query travels right through the lower multiply-accumulate units. Each completed dot product travels up to the vector unit above its column. K and V travel down the head rows. The running maximum, denominator and unnormalized vector move right. Each unfinished query returns to column zero with that state when the key pair changes.

```text
  saved (m, ℓ, u) ──► vector 0 ─────────► vector 1 ──► save or retire
                         ▲                   ▲
                     score 0             score 1
                         │                   │
         replay Q ──► serial MAC 0 ────► serial MAC 1
                         │ K,V               │ K,V
                         ▼                   ▼
                      next head           next head
```

The fixed-window RTL preloads the entire resident KV window and selects the next pair by address. The [separate carry-loop prototype](experimental/carry-loop.md) tests replacing KV in column storage. The long-context experiment models reloading the same physical memories with new pages. It does not implement the page controller in RTL.

* **Key placement.** Four independent queries per column start 32 clocks apart. Each consumes 128 FP16 elements. A single-port SRAM bank pair holds the same 32-element segment across four key pairs. Four simultaneous readers are at distinct segment ages. At a dense handoff with three old queries, only 24 of 576 neighboring whole-segment permutation pairs work. Each surviving pair uses identical permutations. A short tail admits more choices. [Proof, counterexamples and exhaustive search](experimental/stripe-banks.md).
* **Scalar reuse.** The new `lean4` tile time-shares one scalar softmax pipeline between the two score events per head. It keeps both four-lane vector datapaths. Delaying the first vector read lets its result enter the second unit directly. An identity operation handles a masked column. This removes 4,274 of the original striped array's 9,116 flip-flops, with the same 40 memory macros.
* **Clock gating.** The mapped design has 54 logical register gates covering 3,856 of 4,842 flip-flops. Replicating gates to drive at most 24 flip-flops each yields 186 gates, plus 40 more for SRAM. On the reuse window they suppress 4,058,120 flip-flop pulses in 1,408 clocks. Register clock savings and gate overhead are estimated at 33.41 and 3.26 nJ respectively. The [physical export](experimental/asic/clocked_physical.py) reimports each netlist and checks the ordered pin graph, enable connections, fanout and mask loads.

All 41 [shared-scalar records](results/stationary/wave_lean4.csv) match [stripe4](results/stationary/wave_stripe4.csv) in cycles, state digests, SRAM counts, stalls and numerical error. Both use serial FP32 accumulation. Cached controls use their own four-lane summation reference. These are tests of finite FP16 inputs and the repository's FP32 arithmetic, including denormal handling. Final division by the denominator is outside both timings.

## Eight tokens, one head, dimension 128

At the same clock the new tile takes **1,408 versus 3,080 clocks**, a 2.1875× raw rate relative to plain cached W4. Its area and power are also larger. The table applies a common **278,923.572 µm² mapped area budget**, inherited from two SRAM-gated cached tiles, and at most 15 mW at 1.1 V. Each row describes one instance. The [optimizer](analysis/clocked_budget.py) also considers two copies wherever they fit. A single paired two-column tile wins among the six controls at this point.

| Engine | Mapped µm² | Cycles | MHz at cap | Average mW | Jobs/ms | nJ/job |
|---|---:|---:|---:|---:|---:|---:|
| Cached, two columns | 137,074 | 3,080 | 166.67 | 13.02 | 54.11 | 240.63 |
| Rolling, two | 136,620 | 2,849 | 166.67 | 12.91 | 58.50 | 220.67 |
| Paired, two | 151,007 | 2,818 | 166.67 | 14.27 | 59.14 | 241.28 |
| Rolling, four | 232,293 | 1,863 | 103.64 | 15.00 | 55.63 | 269.62 |
| Direct, four | 234,764 | 1,667 | 92.15 | 15.00 | 55.28 | 271.36 |
| Paired, four | 254,205 | 1,667 | 81.70 | 15.00 | 49.01 | 306.06 |
| Original striped | 271,293 | 1,408 | 66.39 | 15.00 | 47.15 | 318.13 |
| **Striped with scalar reuse** | **230,699** | **1,408** | **99.49** | **15.00** | **70.66** | **212.29** |

The new tile needs **14.15 µs** per job. At a fixed 166.67 MHz it would draw 20.94 mW. The model scales dynamic power with frequency while keeping leakage fixed. The main setting uses the reuse activation window, 30 ps gate slew and zero incremental gate wire load. The [540-point comparison](results/stationary/clocked_short.csv) spans two windows, three slews, three loads, five caps, three clock ceilings and two candidates. The 15 mW rate ratio ranges from 1.172× to 1.208× across the 18 activity and clock-gate settings at 166.67 MHz. These settings do not cover process variation.

| Common ceiling at 15 mW | Best control | Lean rate / control rate |
|---|---|---:|
| 166.67 MHz | Paired two-column | 1.195× |
| 200 MHz | Rolling two-column | 1.007× |
| 250 MHz | Rolling two-column | 0.986× |

At the original ceiling, raising only this tile's dynamic energy by 19.47% or leakage by 1.43 mW would eliminate its lead. At 12 mW it already loses by 11.8%. Clock ceilings are sensitivities. Timing at 200 or 250 MHz has not been established. [SRAM gating alone](experimental/stripe-low-power.md) delivered 0.987× against rolling on the short job. Explicit register gating changes that comparison for both sides.

## The long-prompt test that changes the conclusion

The [Azure replay](experimental/stripe-trace.md) uses 8,819 code and 19,366 conversation requests, 40,421,844 context tokens and 60,505,671,906 useful causal updates per head. Only 44 prompts fit eight rows. It models one layer of causal prefill at 16 bytes per 6 ns, or 2.667 GB/s. It uses real lengths and separate activation windows. It omits arrival times, decoding, other layers and whole-device power. Ratios divide total reference time by total candidate time. Values over one favor the striped array.

Repeating the eight-token average yields **1.531×** against finite two-column rolling and **1.230×** against an ideal four-column schedule. It predicts wins over that ideal on 27,775 requests. A 23% increase in long-prompt dynamic energy on the striped side alone erases the aggregate lead. See [request counts and sensitivity](experimental/clocked-lengths.md). This extrapolation is optimistic because useful work occupies more of a long prompt.

I replayed separate [striped](results/stationary/phase_lean4.csv), [two-column](results/stationary/phase_rolling2.csv) and [four-column](results/stationary/phase_rolling.csv) windows on the actual mapped graphs. Each whole-job replay reproduces its previous dynamic power, register pulses and memory accesses. In the reuse trace the striped average is **88.38 pJ/clock**, rising to **170.30** in cycles 544–863 and **189.09** in cycles 736–863. Rolling two-column rises from 55.70 to 74.65. Four-column rises from 87.64 to 143.25. The shorter late window has nine active memory beats per clock. These are samples from the N8 command. Full noncausal pages still need direct measurement.

A full earlier KV page requires 256 fill clocks, 32 visits at 32 clocks apiece and 152 further pipeline clocks. The model charges fill at its traced cost. It prices those final 152 clocks either from the measured drain or at the full selected busy rate. It uses this page average as a single power setting across the entire trace. The controls receive perfectly packed useful work every 115 clocks per column, with no drain, refill energy or transfer stalls. The phase sweep covers plain cached and two- and four-column rolling. It excludes the paired and direct controls whose full-page activity remains uncalibrated.

| Reuse profile | Lean MHz | Ratio vs best perfect schedule | Ratio vs perfect four-column |
|---|---:|---:|---:|
| Whole N8 average | 99.49 | 1.230× | 1.230× |
| 320 busy clocks, measured drain | 65.06 | 1.094× | 1.315× |
| 320 busy clocks, full-cost drain | 60.87 | 1.024× | 1.230× |
| Late 128 clocks, measured drain | 59.18 | 0.995× | 1.196× |
| Late 128 clocks, full-cost drain | 54.99 | 0.925× | 1.111× |

**The strongest active-cycle control is now two-column rolling.** It can sustain about 152.35 MHz in this model. The four-column control needs more power per clock. The [complete sweep](results/stationary/clocked_dense.csv) also includes continuous full activity and asymmetric stress tests. Profile differences are modeling uncertainty, not a statistical confidence interval.

## What if moving the data costs power?

The projected striped payload is 3.914 TB. An optimistic two-query cache moves 15.443 TB and a four-query cache moves 7.743 TB. These counts are at the tile interface. Whether that traffic reaches DRAM depends on the next cache. I varied the price of each transferred bit and charged both engines inside the same 15 mW budget. No price here represents a measured phone.

Under the late, full-cost-drain profile, the candidate catches the original ideal controls at **0.254 pJ/bit**. But the cached tile has room for more query state. The stronger comparison lets it spend that area. Each extra query gets three 32×64 SRAMs for Q and U at 2,285.32 µm² and 78.525 µW per macro. Give it free scalar storage, steering, refill activity and perfect compute overlap. Search every fitting query count plus one or two engines. This is an optimistic design bound with no implemented variable-depth controller.

| Assumed pJ/bit | Best cached live queries | Ratio vs original controls | Ratio vs best expanded cache |
|---:|---:|---:|---:|
| 0 | 2 | 0.925× | 0.925× |
| 0.25 | 3 | 0.999× | 0.984× |
| 0.5 | 4 | 1.068× | 1.007× |
| 1 | 6 | 1.193× | 1.022× |
| 2 | 8 | 1.291× | 1.016× |
| 4 | 11 | 1.405× | 0.973× |
| 8 | 13 | 1.542× | 0.887× |

The result at 0.5 pJ/bit falls from 6.8% ahead to **0.7% ahead** after letting the competition use its spare area. Grant equal traffic at zero extra storage cost and the ratio falls to 0.915×. This is the strongest reason to build the variable-depth tiled control. [Original and equal-byte tests](results/stationary/clocked_traffic.csv) · [Expanded cache sweep](results/stationary/clocked_expanded.csv).

## What actually routed

The ungated originals completed routing and parasitic extraction in the pinned Nangate45 flow with a 6 ns constraint. All five rows have zero reported detailed-router violations, positive worst setup and hold slack, and constant-tie counts matching the initial unconstrained endpoint counts. Two striped jobs had a summary parser error after extraction. The [recovery code](experimental/asic/finish_runs.py) checks the original log and preserves the failed job labels.

| Core side | Tile | Design area µm² | Setup ns | Hold ns |
|---|---|---:|---:|---:|
| 840 µm | [Cached](results/cluster/native_49886009719.csv) | 182,667 | +1.1455 | +0.1049 |
| 840 µm | [Striped](results/cluster/native_49889536474.csv) | 352,410 | +1.2380 | +0.0644 |
| 1050 µm | [Cached](results/cluster/native_49894354966.csv) | 187,579 | +1.0540 | +0.0588 |
| 1050 µm | Circulating K | 395,777 | +1.2679 | +0.0878 |
| 1050 µm | Striped | 358,523 | +1.2389 | +0.0915 |

At the common clock, striped throughput per reported cell area is 1.134× and 1.144× cached, respectively. The 840 µm circulating attempt failed. Moving to a 1050 µm core adds 56.25% footprint. Count agreement on constant endpoints cannot replace full STA coverage. The library uses synthetic SRAM. Vectorless routed power varies dramatically with assumed activity, so it is excluded from the 15 mW conclusions.

The [shared-scalar and rolling batch](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49946288280) and [five explicitly gated layouts](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509) are separate experiments. See the [current extraction table](experimental/native-results.md#physical-implementation). Any sensitivity there that substitutes routed leakage and area still uses pre-layout dynamic activity. No result here establishes post-route workload power, instantaneous power, silicon performance or full-chip power.

## The paper and the next decision

[FuseMax](https://arxiv.org/pdf/2406.10491#page=10) already interleaves work across spatial arrays. [SwiftKV](https://arxiv.org/pdf/2601.10953#page=2) addresses the online update arithmetic. [3D-Flow](https://arxiv.org/pdf/2602.11016#page=4) moves work vertically between tiers. [PLENA](https://www.cl.cam.ac.uk/~tmj32/papers/docs/wu26-isca.pdf#page=6) distributes rows across SRAM banks. The [DAC 2025 multi-row design](https://doi.org/10.1109/DAC63849.2025.11133317) still needs a full-text comparison. The [literature review](experimental/stripe-literature.md) distinguishes the mechanisms.

The defensible question is when a specific 32-clock launch schedule, its conflict-free bank mapping and a shared scalar datapath make a two-column feedback array preferable to a cache of comparable cost. Priority for that combination remains unproven.

1. Build real page replacement and replay with eight live query states. Run repeated full pages, the diagonal, odd tails and backpressure. Compare every returned state to a serial reference.
2. Build two-column cached controls with four, six and eight live query slots. Keep the 115-clock arithmetic, charge all steering and allow the same interface and overlap opportunities.
3. Replay both on long sequences with extracted clock and data capacitances. Measure energy at the next memory boundary. Sweep the achieved clocks, leakage corners and power peaks. Report a win only where the result survives those changes.

## Reproduce

The following commands use Python's standard library and the checked-in evidence. The compressed request file supplies the ordered lengths when the original Azure files are absent.

```powershell
python -B -S analysis/check_stripe_permutations.py
python -B -S analysis/check_stripe_trace.py
python -B -S analysis/check_stripe_low_power.py
python -B -S analysis/clocked_budget.py
python -B -S analysis/check_clocked_budget.py
python -B -S analysis/check_clocked_lengths.py
python -B -S analysis/dense_power.py
python -B -S analysis/traffic_energy.py
python -B -S analysis/check_dense_power.py
```

For new gate replays, first generate the original VCDs, reference CSVs and pinned platform in the [ASIC flow](experimental/asic). The replay needs NumPy and the mapping needs Yosys with clock-gate support. The [map manifests](results/asic/icg_lean4_map.json) include exact commands and input digests. The portable build accepts the existing tool folder via `--portable` on the map and physical export commands.

```powershell
$tiles = 'lean4','stripe4','cached','rolling2','paired2','rolling','paired','direct'
python -B experimental/asic/clocked_tiles.py map $tiles
python -B experimental/asic/clocked_tiles.py replay $tiles
python -B experimental/asic/clocked_phases.py lean4 rolling rolling2 cached
python -B experimental/asic/clocked_physical.py lean4 cached rolling2 paired2 rolling
```
