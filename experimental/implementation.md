# Can a multi-pass array beat cached tiling?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

> Earlier experiment. See the [current synthesis and workload report](../CLUSTERED_ATTENTION.md) and [native routing evidence](native-results.md) for the later schedule and physical comparisons.

**There is a small pre-route win on an eight-token tile.** The [direct-read implementation](direct.md) runs the paired schedule with six fewer SRAM macros. At the same clock-gated power ceiling it projects **1.026× rolling throughput**. With SRAM clocks always running the advantage is 1.078×. Neither establishes a routed ASIC win. At production lengths the original KV-stationary design still loses. A query-stationary schedule with neighbor relays and staggered output leads two independent broadcasts by just 0.25% in the workload model.

[Physical run status](../results/asic/physical-status.md) · [Gate activity](../results/asic/activity_summary.csv) · [Equal budget sweep](../results/asic/activity_budgets.csv) · [All Azure lengths](../results/gap/mapped_lengths.csv) · [Banked storage sweep](../results/gap/banked_summary.csv)

## The small array that beat rolling

The four-column cases use four arithmetic lanes, one head, eight tokens and the same K, V, Q and output port widths. Instead of forwarding each token through three two-bank relays, the new controller selects a different source SRAM for each descending column. The timing of every accepted input and valid output matches the relay version. The design removes 1,344 SRAM writes per job. It still performs 1,152 more reads than rolling.

| Four columns with SRAM clock gates | Rolling | Paired with relays | Paired with direct reads |
|---|---:|---:|---:|
| Mapped cells and macros, µm² | 239,350 | 261,834 | 241,702 |
| Clocks | 1,863 | 1,667 | 1,667 |
| Larger window-average power at 6 ns, mW | 25.327 | 28.750 | 27.051 |
| Frequency at the shared 25.327 mW cap, MHz | 166.67 | 140.75 | 152.95 |
| Latency at that cap, µs | 11.178 | 11.844 | 10.899 |
| Throughput relative to rolling | 1.000× | 0.944× | **1.026×** |
| Mean energy at 6 ns, nJ | 282.57 | 287.10 | 270.08 |

One complete instance of each design fits within the same 261,835 µm² mapped area ceiling. Direct uses 0.98% more area than rolling. The result is unchanged with the smaller 241,703 µm² ceiling for just those two. The [sensitivity calculation](../results/asic/direct_margin.csv) leaves only **0.536 mW of additional direct-only dynamic power at 6 ns** before the advantage disappears. This equals 3.21 pJ per cycle or 4.65 pJ per additional 64-bit read if all differential costs are allocated to those reads. A 0.75 mW surcharge reverses the result to 0.990×. The model has no extracted wiring capacitance.

**The direct-read win does not transfer automatically to the Azure model.** At 216 columns, routing every direct read through the existing 256 B/clock path costs at least 11.50 ms just for KV reads. The [scaling audit](direct-scaling.md) shows how 107 KiB of duplicate data resolves bank collisions but leaves a bandwidth problem. The 3.728 ms result below uses relays. A useful follow-up is a direct-read cluster that shares a stream with its neighbors.

[Gated physical job status](../results/asic/gated_physical_status.csv) · [Gate energy and power](../results/asic/gated_activity_summary.csv) · [Direct RTL measurements](../results/cached/direct.csv)

## Where the original 5.6% went

The [earlier experiment](system-study.md) projected 5.442 ms for the fastest linked system and 5.137 ms for its best cached baseline. That is a 5.6% latency reduction using linked as the denominator, or a 5.9% throughput advantage for cached. The new experiments use a different cost basis and stronger baselines. Compare within the following table. All rows are attention-only, cold, request-weighted means over 8,819 code and 19,366 conversation prompts from the [Azure public traces](real-workloads.md). The 580 mm² budget includes a common 1% control allowance. The 5 ns model clock, 32 heads, d=128, 8 MiB scratch, DMA and memory assumptions are described in the [scheduling study](gap.md). This scale has no routed timing or power data.

| Design | Lanes | Code ms | Conversation ms | Pooled ms |
|---|---:|---:|---:|---:|
| Original linked with registers, historical budget | 4 | 9.46113 | 3.61135 | 5.4417 |
| Linked with banked KV | 4 | 9.42457 | 3.59707 | 5.42048 |
| Blocking cached attention | 8 | 8.43089 | 3.11305 | 4.77699 |
| Rolling cached broadcast | 8 | 7.05588 | 2.35970 | 3.82912 |
| Independent dual broadcast | 8 | 6.92630 | 2.28553 | 3.73761 |
| Paired wave | 8 | 6.91892 | 2.28381 | 3.73412 |
| Paired wave, staggered final output | 8 | 6.91206 | 2.27837 | 3.72824 |

The historical reference is included to identify the original comparison. Its change to the banked row includes a budget change. With the common allowance the best banked implementation takes **13.47% longer** than blocking cached and loses every request against rolling. With 32 heads sharing one KV store, a 34.0% saving on the small linked map becomes about 1.6% of a four-lane interior column. Even giving KV storage zero area and eliminating transfer stalls leaves the best pooled linked floor at 4.793 ms. See the [bounds and assumptions](banked-gap.md).

## How to get closer

1. **Keep queries and running softmax state resident.** The [complete cached RTL](cached.md) fills synchronous SRAM once, executes causal FP16-input/FP32-state attention and emits tagged rows. The [rolling controller](rtl/cached_many_roll.v) uses the idle time after each diagonal to unload a completed query and load the next. Removing the barrier is the largest change in the table after adopting cached tiling.
2. **Pair the ascending and descending query groups.** The [multi-pair RTL](cached-many.md) advances a second key stream one neighbor per step. It adds SRAM relays and supports partial first tiles. It reduces cycles at some lengths and costs cycles at others. This changes what is stationary. It does not establish an advantage for the original KV-stationary array.
3. **Only stagger output if the early drain exceeds the later computation.** The [stagger implementation](stagger.md) passed tests with one output port. Swapping groups of four on eight columns costs 328 extra clocks at four lanes and 152 at eight. At 216 columns, an isolated output controller with supplied completion pulses saves 1,420 clocks. The eight-lane trace projection wins 17,946 of 28,185 jobs over dual broadcast. Losing one column or adding 0.187 clocks per step eliminates that aggregate lead. The full-size dual and paired systems, including DMA and output permutation, remain projections.

## What was implemented and measured

All small cases below use H=1, d=128, W=4, F=4 and eight tokens. The two columns and four columns are distinct comparisons. Each input comes from head zero of the last eight positions in one of two [SantaCoder activation traces](activations.md). The window is evaluated on its own. Counts run from the first KV load to the last accepted output. They exclude resets, command rejection tests and final normalization. The linked testbench also supplies Q and recirculating partial states externally. The cost of implementing this external storage is absent from its mapped area and power.

| Design | Columns | Clocks | Mapped µm² | 32 × 64 macros |
|---|---:|---:|---:|---:|
| Linked registers | 2 | 3,016 | 168,075 | 3 |
| Linked banked | 2 | 3,016 | 110,849 | 7 |
| Cached blocking | 2 | 3,080 | 139,386 | 22 |
| Cached rolling, variable length | 2 | 2,849 | 140,526 | 22 |
| Paired, variable length | 2 | 2,818 | 155,394 | 26 |
| Cached rolling, fixed length | 4 | 1,863 | 239,253 | 28 |
| Paired, fixed length | 4 | 1,667 | 261,716 | 34 |
| Direct bank reads, fixed length | 4 | 1,667 | 241,605 | 28 |

[Linked and cached RTL](../results/asic/rtl.csv) · [Variable-length RTL](../results/asic/rtl_many.csv) · [Fixed-length RTL](../results/asic/rtl_pair.csv) · [LEF and netlist checks](../results/asic/input_checks.json)

## Equal area and power

### First legalized placement

The three two-column cases below have reached the same physical measurement point. These are OpenROAD results after placement and design repair with estimated wire parasitics and an ideal clock. They precede clock-tree repair, detailed routing and extraction. The synthetic SRAM views and Nangate45 cells are for architectural exploration.

| Two-column design | Occupied area, µm² | Utilization | Setup slack at 6 ns | Hold slack |
|---|---:|---:|---:|---:|
| Register-based linked | 204,842 | 29% | +1.1558 ns | +32.6 ps |
| Banked linked | 140,775 | 20% | +1.1989 ns | +27.9 ps |
| Blocking cached | 173,979 | 25% | +1.1927 ns | +28.8 ps |

Banked linked uses 31.3% less placed cell and macro area than linked with registers, and 19.1% less than blocking cached. Every die is the same size. The banked design still relies on external partial-state storage. The [placement table](../results/asic/placement_costs.csv) includes buffer insertions, resizing, wire length estimates and any completed power reports. Run [placement_costs.py](asic/placement_costs.py) to refresh it. The physical clock and power of the four-column direct-read design remain unverified.

### Assumptions used for the power comparison

The physical runs use identical 840 µm square cores and 860 µm square dies. A common footprint limits area but does not make cell utilization identical. [The run log summary](../results/asic/physical-status.md) records completed stages. OpenROAD is running the linked, blocking cached and banked netlists with a 6 ns target. Additional schedules have technology maps and flow checks only. The small probe completed signal routing but missed hold by 49.5 ps. See the [physical methodology](asic-flow.md).

For a separate pre-route estimate, [gate replay](asic/replay_net.py) evaluates the mapped combinational graph, samples flops and synchronous RAMs on each clock edge and hashes the ordered FP32 output words against RTL. Disabled or unwritten data holds its prior value, initially zero. The model counts settled transitions at 1.1 V using 30 ps slew and 5 fF for internal energy lookup, actual mapped pin capacitances for charging, synthetic SRAM Liberty costs and clocked DFFs. It omits glitches, wires, clock trees, external drivers and off-array traffic. The power model cannot substitute for extraction. The independent input-propagated and uniform estimates in [ASIC analysis](asic-flow.md) illustrate activity uncertainty.

[The power sweep](asic/activity_compare.py) uses the larger of the two window-average powers for each design as its 6 ns reference. For each comparison group the area ceiling is the largest mapped member and the base power ceiling is the reference design's power. It holds leakage fixed and scales dynamic power with frequency up to 166.67 MHz. The sweep also varies power from 60% to 140% and uses integer copies within 1 to 32 times the single-block area and power. Multiple copies serve independent jobs with no contention charge. The [thresholds](../results/asic/activity_thresholds.csv) state the clock, dynamic power reduction and cycles needed to win.

At four columns, the 10.52% cycle saving costs 9.39% more mapped area. At the rolling baseline's 37.425 mW ceiling, paired runs at an estimated 141.54 MHz, versus 166.67 MHz for rolling. Paired takes **11.778 µs vs 11.178 µs**, for 0.949× throughput. For the original two-column comparison at 24.799 mW, linked reaches 0.850× cached while banked reaches 1.021×. These estimates charge every SRAM clock.

[Clock gating](sram-gates.md) uses actual integrated gate instances and measured bank enables on both sides. It changes the ranking. The blocking cached array leaves over 88% of possible bank clock pulses unused. Gating those pulses gives cached an estimated 8.1–8.5% throughput advantage over banked under a common per-window power cap. The gated estimates require fresh clock synthesis and hold analysis.

### What would beat rolling?

With integrated clock gates and a 25.327 mW limit, the four-column rolling map takes 11.178 µs. The paired map takes 11.844 µs. To win, the paired block must finish in **1,573 clocks or fewer** at its power-limited frequency, or exceed **149.13 MHz** at 1,667 clocks. The latter requires cutting its dynamic power by more than 5.62% if leakage is unchanged. This numerical similarity to the original 5.6% gap is coincidental. One number is a power threshold on an eight-token test, the other is the earlier latency difference across Azure lengths.

At two columns the gated comparison is harder. At 15.313 mW, rolling takes 17.094 µs, paired 19.580 µs and banked linked 19.590 µs. With ungated SRAMs, banked linked saves 21.8% of energy per window against rolling. Gating both sides instead puts it 12.9% above rolling. The baseline must receive the same power optimizations.

[Clock-gated budget sweep](../results/asic/gated_activity_budgets.csv) · [Break-even thresholds](../results/asic/gated_activity_thresholds.csv) · [Power and energy by design](../results/asic/gated_activity_summary.csv)

## Reproduce and audit

Use the [platform and mapped flow instructions](asic-flow.md), the [activation setup](activations.md) for generating input waveforms, and [scheduler instructions](gap.md) for workload runs. The evidence snapshot includes the short input VCDs, mapped Verilog, and reference hashes. Regenerating the gate JSON from the netlists does not require model weights. After obtaining the pinned Liberty files, use Python, NumPy, Yosys and Icarus from the checkout root.

```powershell
$designs = 'linked','banked','cached','rolling','paired','rolling2','paired2','direct'
foreach ($design in $designs) { python -B experimental/asic/map_arrays.py --case $design }
python -B experimental/asic/check_flow.py
python -B experimental/asic/check_arrays.py
python -B experimental/asic/check_arrays.py --pair
python -B experimental/asic/check_arrays.py --many
python -B experimental/rtl/check_direct.py
python -B analysis/direct_banks.py
python -B experimental/asic/activity_net.py $designs
python -B experimental/asic/replay_net.py $designs
python -B experimental/asic/activity_compare.py
python -B experimental/asic/gate_sram.py
python -B experimental/asic/gate_sram_power.py
python -B experimental/asic/activity_compare.py --gated
python -B analysis/direct_margin.py
python -B experimental/asic/route_report.py
python -B experimental/asic/placement_costs.py
python -B experimental/asic/audit_endpoints.py
python -B experimental/asic/audit_study.py
python -B analysis/gap_banked_checks.py
python -B -m unittest discover -s analysis -p 'check_*.py'
```

The [package script](../analysis/package_asic.py) builds a verified snapshot in `results/mqa-asic-study.zip`. It omits tools, platform libraries, raw request records and model weights. Physical logs in the archive reflect the time it was generated.
