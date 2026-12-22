# ASIC evidence for the matched tiles

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

[Research report](../CLUSTERED_ATTENTION.md) · [RTL results](compact.md) · [Numerical comparison](../results/cluster/matched_tiles.csv) · [Implementation workflow](../.github/workflows/attention-asic.yml)

**Split L4, circulating K** has no complete extracted report in this snapshot.

**Split L4, striped K** reached extraction at 352410 µm². Setup slack is 1.238 ns and hold slack is 0.0644 ns. At a common clock its throughput per reported cell area is 1.134× cached W4.

**Striped, shared scalar** reached extraction at 296323 µm². Setup slack is 1.0943 ns and hold slack is 0.1028 ns. At a common clock its throughput per reported cell area is 1.348× cached W4.

**Split L4, circulating K (1050 µm)** reached extraction at 395777 µm². Setup slack is 1.2679 ns and hold slack is 0.0878 ns. At a common clock its throughput per reported cell area is 1.037× cached W4.

**Split L4, striped K (1050 µm)** reached extraction at 358523 µm². Setup slack is 1.2389 ns and hold slack is 0.0915 ns. At a common clock its throughput per reported cell area is 1.144× cached W4.

**Striped, shared scalar (1050 µm)** reached extraction at 302772 µm². Setup slack is 1.1129 ns and hold slack is 0.0759 ns. At a common clock its throughput per reported cell area is 1.355× cached W4.

The [interleaved MAC and VPU mesh](../INTERLEAVED_ATTENTION.md) uses four serial dot product contexts per column. Its summation order differs from the four-lane cached controls. Each has an independent numerical reference. The earlier feedback comparison below uses one head and shares arithmetic between dot products and value updates.

The three feedback comparison jobs have no complete matched set in this snapshot.

The one-head direct wave needs 3.05% fewer clocks than aligned dual broadcast on 16 tokens. At a shared **34.476 mW gate-replay cap** it instead delivers **1.93% less throughput**. The direct design draws 35.873 mW in its higher-power activation window. It would need to stay below 35.008 mW at the reference frequency to win under this cap and leakage model. Cutting bank writes helps the relay implementation, but leaves it behind the direct version.

With four heads the direct wave leads by **0.38%** under a shared **120.992 mW** gate-replay cap. At 166.67 MHz an extra 0.389 mW on direct alone would erase this lead. Each column now shares a KV read among four processing elements. Mapped areas differ by less than 0.02%. Neither four-head design has a routed timing or power result here.

## Method

Each comparison uses one copy of each design and a common capacity to fit the larger. One-head layouts use an 840 × 840 µm core unless marked 1050 µm, which denotes a 1050 × 1050 µm core. Die side length includes 20 µm of additional margin. Compare within each floorplan. The raw rate is candidate throughput divided by reference throughput at equal frequency. The capped rate assumes fixed leakage, voltage and dynamic energy per clock. With power $P$ measured or estimated at $f_0=1000/6$ MHz, leakage $L$, and common limit $B=\min(P_A,P_B)$, the candidate runs at $f_0(B-L)/(P-L)$. Rate is frequency divided by clocks per tile. The comparison CSV also reports rate per unit cell area at the reference clock. Unused core area receives no fractional throughput credit.

A frequency cap is an operating assumption. Timing, memory service, switching and available slack can all change the ranking. Gate activity and routed vectorless power answer different questions. Neither supplies measured silicon power, thermal limits or spike behavior.

## Gate replay

Both public-code activation windows start at 2,040 for N8 and 2,032 for N16. The mapped ungated netlist is simulated to settled binary values on each rising edge. Its output digest must match the ordered RTL output. A separate simulation of the SRAM enable cones checks reads and writes and an Icarus test checks clock pulses and final readback. The power calculation adds latch-based clock gates, subtracts blocked memory clocks and applies Liberty at 1.1 V, 30 ps and no incremental wire load. It excludes glitch energy, extracted routing and global clock distribution. Each design uses the larger of its two window-average powers.

| Design | Gates | Mapped µm² | Reads | Writes | Window 1 mW | Window 2 mW |
|---|---:|---:|---:|---:|---:|---:|
| [Cluster N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49860101503/job/153642388715) | 34 | 261,176.8 | 5,376 | 3,904 | 28.303 | 28.397 |
| [Dual N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49860101503/job/153642388702) | 28 | 242,590.9 | 4,736 | 3,072 | 29.862 | 29.978 |
| [Overlap N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49861816407/job/153648526569) | 34 | 262,301.4 | 5,376 | 3,904 | 31.086 | 31.195 |
| [Fused cluster N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49860101503/job/153642388718) | 34 | 260,125.0 | 5,376 | 3,904 | 31.988 | 32.103 |
| [Fused dual N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49860101503/job/153642388821) | 28 | 242,331.1 | 4,736 | 3,072 | 30.197 | 30.313 |
| [Dual N16](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49861139111/job/153646032564) | 44 | 282,726.3 | 17,664 | 10,240 | 33.839 | 34.476 |
| [Wave N16](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49861139111/job/153646032544) | 50 | 301,747.1 | 21,376 | 15,808 | 36.863 | 37.524 |
| [Swapped wave N16](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49864837987/job/153659238041) | 50 | 301,661.9 | 21,376 | 14,080 | 36.623 | 37.289 |
| [Direct wave N16](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49862441673/job/153650666855) | 44 | 283,479.9 | 21,376 | 10,240 | 35.212 | 35.873 |
| [Dual N16 H4](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49864837987/job/153659237915) | 80 | 874,258.6 | 56,832 | 37,888 | 120.312 | 120.992 |
| [Direct N16 H4](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49864837987/job/153659238006) | 80 | 874,121.3 | 60,544 | 37,888 | 122.990 | 123.728 |

All counts in this table include resident state as well as KV access. The [rolling and direct N8 inputs](../results/asic/gated_power.csv) predate the separate Linux replays. The H4 cases are synthesis and activity experiments only, with 80 banks and four times the Q and output interface widths. They use the native Ubuntu Yosys package for both designs. Compare within each pair, since the H1 cases use a pinned portable Yosys build. The H4 cells are outside the one-head physical floorplan.

| Reference | Candidate | Clocks A / B | Power A / B (mW) | Cap (mW) | MHz A / B | Raw rate | Capped rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Rolling N8 | Direct N8 | 1863 / 1667 | 25.327 / 27.051 | 25.327 | 166.67 / 152.95 | 1.1176× | 1.0256× |
| Dual N8 | Cluster N8 | 1345 / 1667 | 29.978 / 28.397 | 28.397 | 155.61 / 166.67 | 0.8068× | 0.8642× |
| Dual N8 | Overlap N8 | 1345 / 1410 | 29.978 / 31.195 | 29.978 | 166.67 / 158.36 | 0.9539× | 0.9064× |
| Fused dual N8 | Fused cluster N8 | 1311 / 1295 | 30.313 / 32.103 | 30.313 | 166.67 / 154.93 | 1.0124× | 0.9411× |
| Dual N16 | Wave N16 | 4301 / 4170 | 34.476 / 37.524 | 34.476 | 166.67 / 149.44 | 1.0314× | 0.9248× |
| Dual N16 | Swapped wave N16 | 4301 / 4170 | 34.476 / 37.289 | 34.476 | 166.67 / 150.63 | 1.0314× | 0.9322× |
| Dual N16 | Direct wave N16 | 4301 / 4170 | 34.476 / 35.873 | 34.476 | 166.67 / 158.47 | 1.0314× | 0.9807× |
| Dual N16 H4 | Direct N16 H4 | 4301 / 4170 | 120.992 / 123.728 | 120.992 | 166.67 / 162.21 | 1.0314× | 1.0038× |

## Physical implementation

OpenROAD 2.0-17598-ga008522d8 targets the same [pinned Nangate45 platform](asic/platform.sha256) with synthetic 32 × 64 single-port memories and [6 ns constraints](asic/constraints.sdc). The [Tcl flow](asic/flow.tcl) builds the power grid, places cells and memories, synthesizes clocks, repairs setup and hold, routes and extracts parasitics. The public summaries require a routed flag, zero detailed-router violations and completed SPEF extraction before admitting a power row. The vectorless comparison assumes 10% activity and 50% duty on inputs with reset inactive. Clock gates receive propagated activity, not workload-specific CE traces.

This snapshot contains **21 complete extracted implementations** out of 30 one-head cases. **15** report nonnegative setup and hold slack on timed paths. The unconstrained column is the count at initial setup checking. Constant mask inputs and unused upper result-index bits need separate accounting. A nonnegative slack does not by itself establish coverage of all paths. Router checks do not certify antenna, density, power integrity, fabrication-rule compliance or multicorner signoff.

| Design | Stage | Area µm² | Router DRVs | Setup ns | Hold ns | Unconstrained | Total mW |
|---|---|---:|---:|---:|---:|---:|---:|
| [Stationary, registers](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49860101503/job/153642388659) | SPEF | 207058 | 0 | 1.0675 | -0.0209 | 192 | 544.266 |
| [Cached tile](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49886009719/job/153734205639) | SPEF | 182667 | 0 | 1.1455 | 0.1049 | 1419 | 359.820 |
| [Stationary, SRAM](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49861139111/job/153646032465) | SPEF | 142646 | 0 | 1.1783 | -0.028 | 448 | 347.037 |
| [Direct N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49860101503/job/153642388683) | SPEF | 305448 | 0 | 0.9292 | -0.0268 | 1818 | 532.155 |
| [Rolling N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49861139111/job/153646032496) | SPEF | 301920 | 0 | 1.0612 | -0.0678 | 1818 | 25.953 |
| Cluster N8 | No complete report | — | — | — | — | — | — |
| Dual N8 | No complete report | — | — | — | — | — | — |
| [Overlap N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49861816407/job/153648526569) | SPEF | 326326 | 0 | 1.1584 | -0.1055 | 2202 | 29.220 |
| [Fused cluster N8](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49860101503/job/153642388718) | SPEF | 325827 | 0 | 1.002 | -0.0713 | 2189 | 500.697 |
| Fused dual N8 | No complete report | — | — | — | — | — | — |
| Dual N16 | No complete report | — | — | — | — | — | — |
| Wave N16 | No complete report | — | — | — | — | — | — |
| Swapped wave N16 | No complete report | — | — | — | — | — | — |
| Direct wave N16 | No complete report | — | — | — | — | — | — |
| Serial feedback | No complete report | — | — | — | — | — | — |
| [Staggered feedback](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49872836831/job/153687490129) | SPEF | 204917 | 0 | 1.189 | 0.0716 | 1676 | 452.067 |
| [Paired cached tile](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49872836831/job/153687490099) | SPEF | 198675 | 0 | 1.1102 | 0.1067 | 1664 | 43.002 |
| Split L4, circulating K | No complete report | — | — | — | — | — | — |
| [Split L4, striped K](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49889536474/job/153746572932) | SPEF | 352410 | 0 | 1.238 | 0.0644 | 2560 | 692.173 |
| [Striped, shared scalar](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49946288280/job/153946859924) | SPEF | 296323 | 0 | 1.0943 | 0.1028 | 2560 | 39.780 |
| [Rolling W4, two columns](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49946288280/job/153946859835) | SPEF | 183241 | 0 | 1.2119 | 0.1016 | 1431 | 23.623 |
| [Cached tile (1050 µm)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49894354966/job/153763585513) | SPEF | 187579 | 0 | 1.054 | 0.0588 | 1419 | 371.823 |
| [Split L4, circulating K (1050 µm)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49894354966/job/153763585666) | SPEF | 395777 | 0 | 1.2679 | 0.0878 | 2560 | 57.894 |
| [Split L4, striped K (1050 µm)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49894354966/job/153763585544) | SPEF | 358523 | 0 | 1.2389 | 0.0915 | 2560 | 711.846 |
| [Striped, shared scalar (1050 µm)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49946288280/job/153946859889) | SPEF | 302772 | 0 | 1.1129 | 0.0759 | 2560 | 40.679 |
| [Striped, shared scalar (DFF and RAM gates)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509/job/153954556830) | SPEF | 289589 | 0 | 1.2926 | 0.1103 | 2560 | 14.001 |
| [Cached tile (DFF and RAM gates)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509/job/153954556710) | SPEF | 175954 | 0 | 1.2192 | 0.0957 | 1419 | 103.825 |
| [Rolling W4, two columns (DFF and RAM gates)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509/job/153954556716) | SPEF | 176417 | 0 | 1.2071 | 0.0853 | 1431 | 13.282 |
| [Paired cached tile (DFF and RAM gates)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509/job/153954556728) | SPEF | 191537 | 0 | 1.087 | 0.0711 | 1664 | 13.385 |
| [Rolling W4, four columns (DFF and RAM gates)](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509/job/153954557782) | SPEF | 300477 | 0 | 1.1286 | 0.0452 | 1818 | 67.548 |

### Clock-gated layouts at 15 mW

The [five additional routes](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509) include actual replicated register gates and one clock gate per SRAM. Each [physical input](asic/clocked_physical.py) is checked by reimporting the structural netlist. The [15 mW study](../STRIPED_ATTENTION.md) defines the activity profiles and their limitations.

Substituting routed area and leakage into mapped activity yields **0.927×** the best of the four routed controls on eight tokens (Rolling W4, two columns (DFF and RAM gates)). The cell area budget is 351,908 µm², twice routed cached. The table uses the reuse input, 15 mW average, 1.1 V and a 166.67 MHz ceiling. Dynamic energy still comes from the pre-layout replay. This sensitivity excludes extracted clock and interconnect switching. The long-prompt model covers cached and the two rolling schedules.

| Active window | Lean MHz | Fastest ideal control | Rate vs ideal | Rate vs finite single C2 |
|---|---:|---|---:|---:|
| whole | 76.35 | 1 × cached | 1.174× | 1.175× |
| page_dense | 46.71 | 1 × rolling2 | 0.902× | 0.903× |
| drain_late | 45.41 | 1 × rolling2 | 0.877× | 0.878× |
| page_late | 42.20 | 1 × rolling2 | 0.815× | 0.816× |

The [endpoint audit](../results/cluster/native_endpoints.csv) reconciles the number of constant ties with the initial warning count for each available implementation. The cached tile's 1,419 warnings match 1,408 high mask bits and 11 zero upper index bits. The audit inspects the mapped connectivity directly, including clock sources and one consumer per tied mask bit. Count agreement is supporting evidence. A timing tool's per-endpoint path listing is still needed for full coverage.

### Matched routed power estimates

| Reference | Candidate | Clocks A / B | Power A / B (mW) | Cap (mW) | MHz A / B | Raw rate | Capped rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Stationary, registers | Cached tile | 3016 / 3080 | 544.266 / 359.820 | 359.820 | 109.64 / 166.67 | 0.9792× | 1.4885× |
| Stationary, SRAM | Cached tile | 3016 / 3080 | 347.037 / 359.820 | 347.037 | 166.67 / 160.66 | 0.9792× | 0.9439× |
| Rolling N8 | Direct N8 | 1863 / 1667 | 25.953 / 532.155 | 25.953 | 166.67 / 5.55 | 1.1176× | 0.0372× |
| Paired cached tile | Staggered feedback | 2818 / 2482 | 43.002 / 452.067 | 43.002 | 166.67 / 13.88 | 1.1354× | 0.0946× |

The inferred 25.953 mW for rolling and 532.155 mW for direct N8 differ by more than 20×, despite similar gate replay estimates. Exclude this vectorless ranking from performance conclusions until workload activity and clock propagation are reconciled.

Treat a capped rate as a sensitivity estimate wherever either setup or hold slack is negative or endpoint coverage is unresolved. Reducing frequency cannot repair a hold failure. Area is the OpenROAD design-area report after repair. Earlier mapped areas count standard cells and macros before physical buffering.

## Audit trail

The [lower-density implementation](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49894354966) retains the mapped netlists and constraints with a 1050 µm core and 0.39 target placement density. This increases the footprint by 56.25%. The 840 µm circulating array stopped at global routing with congestion after hold repair. The larger run extracted all three original designs despite the aggregate workflow failure. The [shared scalar and rolling control batch](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49946288280) uses the same libraries and 6 ns clock. All these physical netlists have ungated clocks. Workload estimates with clock gating remain separate.

Two striped 840 µm jobs completed extraction, then the first version of the report parser required an incorrect Verilog module name. Both summaries are recoverable from the original logs using the corrected parser. The result collector verifies the run revisions, routed status, zero violations, area, slack, endpoint count and power components. Original GitHub failure labels remain in the CSV.


The [circulating array and cached control](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49886009719) and [striped array](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49888354889) use a 6 ns period and 150 ps hold repair margin. All three physical inputs use ungated memories. The matched area comparison above requires a completed cached route from the circulating array run. The physical table retains earlier completed results when a new attempt fails.

The first [circulating attempt](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49886009719/job/153734205591) stopped after clock synthesis. The tool found 15,039 endpoints requiring hold repair and inserted 31,418 buffers before reaching RSZ-0060. Its −0.3573 ns pre-repair hold slack and 356,405 µm² placement estimate are intermediate values. The [second pass for both split arrays](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49889536474) raises the [resizer buffer limit](https://github.com/The-OpenROAD-Project/OpenROAD/blob/a008522d8/src/rsz/src/Resizer.tcl#L557-L562) from 20% to 45%. Timing targets, core dimensions, libraries and netlists are unchanged. Cached W4 retains the original limit. All inserted cells count toward reported area.

The [feedback comparison](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49872836831) requests a 150 ps hold repair margin for all three cases. Its original summary script omitted those case names. For this batch only, the [recovery script](asic/finish_runs.py) can read the archived OpenROAD text logs. The job conclusion retains the original reporting failure. Admission still requires the physical completion checks above.

The [first native run](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49857347180) reached clock-tree synthesis. OpenSTA's handling of unused unknown-valued aliases created a ground net that TritonRoute refused at pin access. The [physical input check](asic/physical_netlist.py) deletes only alias assignments with proven absence of readers, preserving the original functional map for power replay. The corrected flow also reserves 45 ps of hold margin and 80 ps of setup margin. Earlier [local emulator logs](../results/asic/physical-status.md) are historical. Two local jobs timed out and the remaining obsolete local runs were retired.

Some runner attempts stopped before physical work because an Ubuntu mirror was updating. The swap design also required checking two unused vector bits separately. Failed attempts remain in the evidence. A failed physical attempt can still have a verified, separate activity result. The comparison takes the latest complete physical result per design and checks that repeated activity results agree on hashes and measurements.

[native_49857347180](../results/cluster/native_49857347180.csv) · [native_49860101503](../results/cluster/native_49860101503.csv) · [native_49861139111](../results/cluster/native_49861139111.csv) · [native_49861816407](../results/cluster/native_49861816407.csv) · [native_49862441673](../results/cluster/native_49862441673.csv) · [native_49864837987](../results/cluster/native_49864837987.csv) · [native_49872836831](../results/cluster/native_49872836831.csv) · [native_49886009719](../results/cluster/native_49886009719.csv) · [native_49888354889](../results/cluster/native_49888354889.csv) · [native_49889536474](../results/cluster/native_49889536474.csv) · [native_49894354966](../results/cluster/native_49894354966.csv) · [native_49946288280](../results/cluster/native_49946288280.csv) · [native_49948576509](../results/cluster/native_49948576509.csv) · [energy_49858963221](../results/cluster/energy_49858963221.csv) · [energy_49860101503](../results/cluster/energy_49860101503.csv) · [energy_49861139111](../results/cluster/energy_49861139111.csv) · [energy_49861816407](../results/cluster/energy_49861816407.csv) · [energy_49862441673](../results/cluster/energy_49862441673.csv) · [energy_49864837987](../results/cluster/energy_49864837987.csv)

## Reproduction

Run the [workflow](../.github/workflows/attention-asic.yml) on a research branch with selected design names in [native-batch.json](asic/native-batch.json). The [case list](asic/native_inputs.py) contains every supported design. The five earlier mapped tops are supplied as compressed, hash-checked structural Verilog. Other jobs map the RTL and verify the checked-in traces. Temporary Actions artifacts retain logs and physical outputs for 30 days. The CSVs above preserve stage, timing, power, job links and artifact identifiers. To regenerate the tables from those CSVs run

~~~powershell
python -B analysis/cluster_comparison.py
python -B analysis/native_report.py
~~~

To refresh a run from public metadata use the numeric run identifiers from the evidence filenames as arguments to [native_fetch.py](asic/native_fetch.py). The public subset lacks full path reports. Review the archived logs or rerun the workflow before treating timing as closed.
