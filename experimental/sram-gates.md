# Gating the SRAM clocks

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

This experiment changes one feature of the eight mapped arrays. Each physical 32 × 64 SRAM gets its own Nangate45 `CLKGATE_X1`, even when banks share an enable. The gate's E pin sees the bank's original CE, the ungated clock feeds CK and only that bank's clock pin sees GCK. CE remains connected at the SRAM. The design uses no new gating for register storage. This isolates the impact of stopping unused SRAM clocks.

## Evidence and scope

[The insertion script](asic/gate_sram.py) checks the original map and library SHA-256, inserts real mapped cell instances, reads each transformed netlist back, checks enable and fanout, then verifies that reversing the edits restores the original text. The eight files are `results/asic/gated_{linked,banked,cached,rolling,paired,rolling2,paired2,direct}.v`. Each keeps the original top name and should be loaded separately.

For every bank the script walks backward from CE and WE through the Yosys connectivity, including register D inputs, and evaluates the resulting control logic using the library Boolean functions. Only the input trace reader and the cell expression helper are shared with the full replay. The [per-bank results](../results/asic/gated_banks.csv) count enables and transitions between the first KV load and the end of the measured window. The startup sequence before loading is excluded. Both traces give these same counts.

| Map | Gates | Cycles | Reads | Writes | Additional µm² |
|---|---:|---:|---:|---:|---:|
| Linked | 3 | 3,016 | 2,304 | 2,304 | 10.374 |
| Banked | 7 | 3,016 | 5,376 | 2,816 | 24.206 |
| Cached | 22 | 3,080 | 4,736 | 3,072 | 76.076 |
| Rolling | 28 | 1,863 | 4,224 | 3,072 | 96.824 |
| Paired | 34 | 1,667 | 5,376 | 4,416 | 117.572 |
| Rolling, two columns | 22 | 2,849 | 4,736 | 3,072 | 76.076 |
| Paired, two columns | 26 | 2,818 | 6,144 | 4,608 | 89.908 |
| Direct, four columns | 28 | 1,667 | 5,376 | 3,072 | 96.824 |

The [Icarus test](asic/gate_sram_tb.sv) uses the low-transparent latch and AND function from the [pinned standard cell library](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib#L34957-L35302). It drives the measured CE and WE patterns into gated and ungated copies of the project memory model. Addresses and data are synthetic. Each bank is initialized, each active read is compared and the test reads every location at the end. It flips E during every high clock phase to check for extra or truncated pulses. For stable CE at the active edge, CE=1 passes one pulse and CE=0 makes no memory update in either version. An inactive SRAM output is a don't-care. The ungated test model drives X on inactivity while the gated version can retain its last value. The test checks only valid reads. The original full replay validates numerical output. The transformation checks and the gated test cover clock behavior and memory transactions, without re-simulating the arithmetic after gate insertion.

The [Icarus run](../results/asic/gated_icarus.log) passed all 39,952 measured cycles, exactly 129,408 bank clock pulses and final readback. The full replay independently counted the same in-window accesses. It also identified eight reads and seven writes before the first load in linked and 26 reads and seven writes in banked. They are excluded from these results.

## Modeled results

The following [replay projections](../results/asic/gated_power.csv) use 6 ns, 30 ps ICG input slew and 25 fF total load on each GCK pin. Energy is for the entire eight-token job. Each trace represents a single head.

| Map | Blocked pulses | Ungated baseline mW | Gated baseline mW | Gated reuse mW | Gated baseline nJ | Gated reuse nJ |
|---|---:|---:|---:|---:|---:|---:|
| Linked | 49.07% | 28.966 | 28.231 | 28.337 | 510.87 | 512.79 |
| Banked | 61.20% | 18.397 | 16.253 | 16.359 | 294.11 | 296.04 |
| Cached | 88.48% | 24.749 | 14.970 | 15.019 | 276.64 | 277.55 |
| Rolling | 86.01% | 37.329 | 25.232 | 25.327 | 282.04 | 283.11 |
| Paired | 82.72% | 42.781 | 28.658 | 28.750 | 286.64 | 287.56 |

**Storage choice changes the result.** Cached spends fewer active bank pulses per job than banked despite its larger storage capacity. It saves 39.5% of modeled baseline power with gating, compared with 11.7% for banked. Paired saves 196 cycles relative to rolling but uses 2,496 more bank pulses. At the library's assumed macro energy that leaves paired 1.6% higher in modeled job energy.

For each [comparison](../results/asic/gated_comparison.csv), the power cap B equals the smaller of the two gated totals at the reference frequency. For N copies with leakage L and dynamic power D per copy, the modeled frequency is `166.667 MHz × max(0, B / N − L) / D`. Compare work rates as N times frequency divided by measured cycles. The area calculation fills the larger of the two gated mapped footprints with continuous copies. Extra copies incur leakage even if frequency must drop. This extrapolation assumes complete utilization of the area and ignores fragmentation and shared resources. It is not an optimal integer design under an area ceiling.

| Speed ratio | Equal power, one each | Equal power, area filled |
|---|---:|---:|
| Cached over banked | 1.081–1.085× | 1.144–1.148× |
| Paired over rolling | 0.943–0.944× | 0.971–0.973× |

Ranges cover two traces and nine ICG slew and load settings. The [separate macro sensitivity](../results/asic/gated_macro_sensitivity.csv) varies only the active bank's internal clock energy with unchanged pin capacitance and all other costs held constant. Paired and rolling reach the same fixed-clock energy when this term is approximately 38–40% of its library value. A lower term favors paired. This threshold shows why the result depends on macro characterization.

## Energy model

[The calculation](asic/gate_sram_power.py) starts from settled gate activity for the original mapped design, checks access and cycle counts and retains all RAM data, CE, control and surrounding logic costs. Each blocked clock pulse removes two macro internal clock events and one full 25 fF charging cycle, totaling 3,027.55 fJ per bank. That unusually large per-cycle cost is specific to the [synthetic memory model](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45/lib/fakeram45_32x64.lib). A compiled macro that already shuts off most clock energy when CE is low could yield much less additional benefit.

The [gate characterization](../results/asic/gated_characterization.csv) charges both ICG input clock edges every cycle, each enable transition and both GCK edges on each passed pulse. It uses the largest available internal energy across CK and E conditions by edge and the enabled GCK tables, with input pin charging and 48.647 nW leakage per gate. The macro clock load is counted once. The sweep changes ICG input slew over 15, 30 and 60 ps and adds 0, 10 or 25 fF of hypothetical GCK wire load. Other logic keeps its original assumptions. These are modeled scenarios at 1.1 V. Changes in upstream driver slew, CTS buffers, hazards and physical routing are excluded.

**Timing remains open.** At 30 ps input slew and 25 fF load, the gate adds approximately 90 ps rising and 104 ps falling delay. Existing ungated worst hold margins were only 15–17 ps on the two-column maps. This does not prove a violation on a specific path. The gated designs need clock balancing and fresh clock-gating setup, hold, pulse-width, slew and path checks. No frequency here is a validated gated implementation limit.

## Direct reads

With the same 30 ps slew and zero added wire load, the gated direct design uses 241,702 µm² and averages 270.08 nJ per eight-token command at 6 ns. Gated rolling uses 239,350 µm² and 282.57 nJ. Using a common cap based on the larger of the two rolling window averages gives direct 1.0256× throughput. The [integer area sweep](../results/asic/gated_activity_budgets.csv) keeps the aggregate area and power budgets identical within each group. The [differential power sensitivity](../results/asic/direct_margin.csv) separately tests extra interconnect costs on direct reads.

## Reproduce

Use the platform, eight mapped netlists, corresponding Yosys gate JSON, VCD files and same-window activity CSVs from the mapped replay. From the checkout root run the following. On Windows append `--windows-library ../mqa-systolic-review/iverilog/Library` to the first command.

```sh
python experimental/asic/gate_sram.py
python experimental/asic/gate_sram_power.py
```
