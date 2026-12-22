# Array implementation and power checks

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

> Earlier experiment. See the [current synthesis and workload report](../CLUSTERED_ATTENTION.md) and [native routing evidence](native-results.md) for the later schedule and physical comparisons.

The physical question is how much of the two-column storage difference survives a fair SRAM baseline. All three maps use one head, four lanes, two arithmetic PEs and the same Nangate45 standard cells. The cached design has eight KV entries and accepts four K and four V elements per fill cycle. It stores more KV entries than the stationary versions. A per-array area or power ratio alone cannot establish throughput.

## Mapped results

| Design | How KV is stored | DFFs | 32 × 64 SRAMs | Mapped area, µm² | Setup / hold slack at 6 ns, ns |
|---|---|---:|---:|---:|---:|
| linked | Stationary registers | 11,497 | 3 | 168,075.368 | +1.5265 / +0.0173 |
| banked | Stationary synchronous SRAM | 3,545 | 7 | 110,848.584 | +1.5925 / +0.0173 |
| cached | Shared KV SRAM | 2,942 | 22 | 139,385.710 | +1.5664 / +0.0151 |

The cached map saves 17.1% area relative to linked. Against banked it uses 25.7% more area. [Input checks](../results/asic/input_checks.json) sum the individual LEF areas including 2,285.32 µm² for each synthetic RAM. Those sums exclude routing space, taps, power distribution, clock tree and later buffering. The physical runs request the same core dimensions. Their die area is consequently the same.

These slacks use the unplaced netlist, ideal clock and no wire RC. A positive margin of 15–17 ps on hold is small enough that skew can change its sign. The [standalone flow](asic/flow.tcl) makes later timing and power stages explicit. Use the deepest **common completed stage** for comparisons. The [log snapshot](../results/asic/flow_status.csv) and [timing and power table](../results/asic/flow_timing.csv) distinguish early estimates from completed stages. Only the small probe had an extracted route in the reviewed snapshot.

### Timing warnings

[The endpoint audit](asic/audit_endpoints.py) counts direct constant drivers and their loads in each hashed netlist. The pinned [OpenSTA timing check](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/search/CheckTiming.cc#L220-L294) looks for clocked arrivals. Constant write masks account for 192 linked warnings (3 × 64) and 448 banked warnings (7 × 64). The cached 1,419 correspond to 22 × 64 such bits and 11 directly tied outputs, `out_index[15:5]`. Every DFF and RAM clock connects to the primary clock. The [counts](../results/asic/endpoint_checks.csv) and [predicted endpoint names](../results/asic/constant_endpoints.csv) reconcile exactly. This was a structural reconciliation. For direct enumeration and a sweep of external max delays from 0.60 to 1.20 ns, run [timing_review.tcl](asic/timing_review.tcl) in a separate process for linked and cached. No false paths were added.

## Two different power questions

**What does OpenSTA infer from a common input prior?** The main flow sets input activity to 0.10 transitions/cycle at duty 0.5, holds reset low and propagates activity. The [unplaced pair](../results/asic/equal_power_unplaced_no_wire.csv) produced the following estimates at 6 ns. The last column extrapolates to a shared 219.1782 mW budget.

| Design | Total mW | Combinational mW | Relative to uniform 10% model | Power-only MHz |
|---|---:|---:|---:|---:|
| [Linked](../results/asic/linked-power.log) | 335.0323 | 306.7093 | 11.21× | 108.40 |
| [Cached](../results/asic/cached-power.log) | 219.1782 | 193.0870 | 8.83× | 166.67 |

The large difference comes mainly from combinational estimates. OpenSTA sums contributions from input transitions using Boolean differences and caps the register output transition rate at one per cycle. Reconverging combinational logic has no such cap in [this implementation](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.cc#L552-L688). The uniform model instead assigns a fixed rate to each settled signal. It also fixes slew and load for the internal tables. The later [mapped gate replay](implementation.md) evaluates settled switching on two specific input windows. These scenarios are neither bounds nor silicon measurements.

OpenSTA [accumulates the total and groups separately](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.cc#L220-L242). Their printed values differ by 0.0191% linked and 0.00015% cached. The comparison uses the reported grand total and records the residual. The parser checks total against groups to 0.05% and against internal plus switching plus leakage to 0.003%.

**What if every data signal switches equally often?** [The independent sensitivity script](asic/liberty_sensitivity.py) counts mapped cells and sink capacitances. Each register pays both clock edges regardless of enable. DFF conditional table energies are weighted by symmetric data flips. Combinational internal energy averages both polarities and related-pin table entries for a settled output event. Data charging costs ½αCV² for α total transitions per cycle. Direct reset pins, tied outputs and SRAM write masks are static. Generic tie cell leakage is omitted. The [synthetic SRAM](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45/lib/fakeram45_32x64.lib) charges 1,498.65 fJ per clock edge plus 25 fF clock load per bank, with separate data and control terms. This assumes continuously clocked banks and excludes hazards, wires, clock distribution, external driver internals and off-array memory.

| Uniform transitions per cycle | Linked mW | Banked mW | Cached mW | Cached scaled to linked mapped area, mW |
|---:|---:|---:|---:|---:|
| 0.05 | 25.342 | 14.019 | 21.814 | 26.304 |
| 0.10 | 29.899 | 17.032 | 24.836 | 29.947 |
| 0.20 | 39.013 | 23.058 | 30.879 | 37.235 |

These are scenario estimates at 166.667 MHz, 1.1 V, 30 ps and 5 fF. [All designs](../results/asic/liberty_all.csv) include sweeps of 15 and 60 ps or 2 and 10 fF for internal energy. At 10%, scaling cached to 1.206 copies in the mapped area of one linked array requires 29.947 mW. That is 20.6% above one cached copy, and within 0.2% of one linked copy. At 5% and 20% the ordering reverses. In this model, storage choice matters more than the small difference between those two scaled points. Fractional copies are a density extrapolation that neglects integer tiling, shared resources and routing overhead.

For each matched comparison, use the smaller total at 6 ns as the shared power cap B. Hold leakage L constant and scale dynamic power D linearly with clock rate. The power-only ceiling in MHz is `(1000 / 6) × max(0, B − L) / D`. For A fractional copies use B/A instead. The approximate setup ceiling is `1000 / (6 − setup_slack_ns)`. The reported model frequency takes the smaller ceiling. Check the hold-gated column before using it. Negative hold cannot be repaired by slowing the clock. Missing timing leaves timing-qualified cells blank. Power-limited ceilings are extrapolations at fixed voltage and activity.

At the uniform 10% point, a [linked versus cached](../results/asic/liberty_sensitivity.csv) budget of 24.836 mW yields power-only ceilings of 134.59 and 166.67 MHz. For [banked versus cached](../results/asic/liberty_banked_vs_cached.csv), the 17.032 mW cap instead yields 166.67 and 105.19 MHz. Each pair has its own budget. Use actual cycle counts, including reload and output stalls, to translate a common frequency or power cap into work per second.

## Four-column rolling versus paired schedule

Both variants have H=1, C=4, W=4, N=8 and F=4. Each has four full arithmetic PEs. Rolling retires results while loading new queries. Paired loads second-tile queries in descending order and relays K and V. Its three extra relay links cost six additional SRAMs.

| Design | DFFs | SRAMs | Mapped area, µm² | Uniform 5%, mW | Uniform 10%, mW | Uniform 20%, mW |
|---|---:|---:|---:|---:|---:|---:|
| Rolling | 5,690 | 28 | 239,253.168 | 33.787 | 39.614 | 51.269 |
| Paired, SRAM relay | 6,036 | 34 | 261,716.488 | 38.259 | 44.395 | 56.667 |

Paired adds 9.39% mapped area and 12.07% modeled power at 10% activity, 30 ps and 5 fF. In the [four-column comparison](../results/asic/liberty_rolling_vs_paired.csv), a 39.6145 mW budget permits 166.67 MHz rolling and 145.51 MHz paired under the power model alone. The four-column maps have no timing evidence in this comparison. At those assumed frequencies, paired would have to remove 12.69% of cycles just to break even. The [unstalled RTL cases](../results/cached/paired.csv) remove 10.52% (1,863 to 1,667 cycles) and agree bit for bit on all returned state words.

[The joined comparison](../results/asic/paired_sensitivity.csv) verifies all 1,040 state words via exact hashes per test. It reuses five RTL cases across 15 power assumptions each. The 75 projections are correlated sensitivity checks. The speed ratio is paired over rolling, so a value above one favors paired.

| Constraint | Unstalled rate ratio at 10%, 30 ps, 5 fF | Rate range across all projections | Paired wins |
|---|---:|---:|---:|
| Same clock | 1.1176 | 1.0592–1.1176 | 75/75 |
| Same clock, per mapped area | 1.0217 | 0.9683–1.0217 | 30/75 |
| Same power, one array each | 0.9757 | 0.9083–0.9989 | 0/75 |
| Same power and continuous mapped area | 0.9929 | 0.9278–1.0114 | 10/75 |

The central unstalled case takes an estimated 11.178 µs rolling and 11.456 µs paired at the shared power cap. At the **same 6 ns clock** the modeled energy for eight tokens is 442.81 nJ rolling and 444.04 nJ paired. The final table row scales the paired array to 0.9142 copies per rolling footprint, with the available power divided by that fractional count. This is a throughput-density model. A fractional array cannot execute a request. Margins this small warrant a gate-level activity replay, clock-tree analysis and routed timing before making an efficiency claim.

## Reproduction

Run from the checkout root. Use Python 3 with NumPy and Tcl/Tk plus Yosys with ABC. The platform script checks all 13 files against the [SHA-256 manifest](asic/platform.sha256) for a [pinned Nangate45 platform](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45). For portable Yosys, append `--portable ../mqa-systolic-review` to map_arrays and `--wasi-root ../mqa-systolic-review` to map_smoke.

```sh
python experimental/asic/platform_files.py
python experimental/asic/map_arrays.py
python experimental/asic/map_arrays.py --case banked
python experimental/asic/map_arrays.py --case rolling
python experimental/asic/map_arrays.py --case paired
python experimental/asic/map_arrays.py --case rolling2
python experimental/asic/map_arrays.py --case paired2
python experimental/asic/map_arrays.py --case direct
python experimental/asic/map_smoke.py
python experimental/asic/check_flow.py
python experimental/asic/equal_power.py --self-test
```

The check validates file hashes, views, macro counts, cell areas, placement geometry, Tcl control flow and proxy ports. Its Tcl stubs produce no physical results. The `linked_smoke` and `cached_smoke` maps retain array control and storage while replacing floating-point operations with simple bit operations. Use them only to exercise physical tools.

With OpenROAD `v2.0-17598-ga008522d8` in a Linux shell, run fresh processes from the same checkout. The following example uses a Linux environment with two threads. On the Windows ARM host the executable ran inside a local emulated Linux guest.

```sh
for design in probe linked cached
do
    ASIC_CASE=$design ASIC_STOP=power openroad -threads 2 -no_init -no_splash -exit experimental/asic/flow.tcl > results/asic/$design-power.log 2>&1
done
ASIC_CASE=banked ASIC_SKIP_EARLY_POWER=1 ASIC_STOP=power openroad -threads 2 -no_init -no_splash -exit experimental/asic/flow.tcl > results/asic/banked-power-direct.log 2>&1
```

Refresh the status from Windows or Linux with the commands below. The first reads complete lines in existing logs, including logs copied back from a VM. A missing completion marker means the requested stage was unconfirmed. Check the log timestamp and the process before assuming the run is still live. The direct banked job skips intermediate power propagation to allow placement to proceed. Timing is reported at every stage.

```sh
python experimental/asic/flow_status.py
python experimental/asic/audit_endpoints.py
python experimental/asic/liberty_sensitivity.py --extra banked rolling paired
python experimental/asic/equal_power.py
```

For the four-column join use Icarus Verilog to generate the RTL measurements if needed. On Windows the two RTL scripts accept `--windows-library ../mqa-systolic-review/iverilog/Library`. If `results/cached/paired.csv` is already available, only the final command is needed after the power sweep.

```sh
python experimental/rtl/check_cached.py
python experimental/rtl/check_cached_pair.py
python experimental/asic/paired_sensitivity.py
```

The [constraints](asic/constraints.sdc) set 100/30 ps setup/hold uncertainty, 30 ps input and clock transition, 0.60 ns maximum I/O delays, 0.10/−0.05 ns minimum input/output delays and 5 fF output loads. The [flow](asic/flow.tcl) starts with an 840 µm square core and 860 µm die, opposing SRAM columns, a metal 1/4/7 grid, random pin placement and placement density 0.56. Clock characterization uses four slew and four capacitance steps, with the underlying setters for the [pinned wrapper](https://github.com/The-OpenROAD-Project/OpenROAD/blob/a008522d8/src/cts/src/TritonCTS.tcl#L36-L65). Optional stops are `load`, `floorplan`, `place`, `cts`, `global`, `route` and `power`.

The 11-instance [probe](asic/probe.v) uses a 168 µm core, relaxed placement convergence and setup-only repair. It completed detailed routing with zero reported routing violations and SPEF extraction. Its [log](../results/asic/probe-power.log) reports 0.64645 mW at 10% with +5.0324 ns setup and **−0.0495 ns hold**. This checks the tool path and demonstrates why a successful route alone is insufficient for timing closure.

[equal_power.py](asic/equal_power.py) accepts only complete 10% reports from the same stage in both full logs. It exports `equal_power.csv` plus one CSV per matched stage. The extracted stage also requires a completed route with zero reported routing violations. Final power sweeps 5%, 10% and 20% input priors. If using `ASIC_VCD`, supply `ASIC_SCOPE`, inspect annotation coverage and note the 20% fallback for missing inputs. Validate workload activity on the mapped design before drawing conclusions about energy per token.

For a faster, separate OpenSTA sensitivity use `ASIC_CASE=linked openroad -no_init -no_splash -exit experimental/asic/quick_power.tcl`. Repeat for each design with separate logs. Global activity skips up to [99 rounds of sequential propagation](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.hh#L208) and [overrides reset annotations while retaining clock and constant handling](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.cc#L1131-L1155). Keep those results separate from input-propagated runs.


## Additional four-column physical comparison

After the [gated mapping](sram-gates.md), run `python -B experimental/asic/route_gated.py` in a checkout with native OpenROAD. The launcher verifies the hashes of both netlists and runs them sequentially on the same 840 µm square core. It preserves existing logs by refusing to start in a directory containing the previous matched run. The Windows run uses a local offline guest with the pinned OpenROAD build and checks available physical and commit memory before starting each new guest.

The [job log](../results/asic/gated_physical_status.csv) distinguishes queued work from completed physical stages. To avoid the expensive vectorless estimate at intermediate stages the extra pair reports early timing and defers power estimation until extraction. The jobs write `gated_rolling-power-match.log` and `gated_direct-power-match.log`. A shared power table is produced only if both reach a common complete power report. The pre-route replay and post-route vectorless power use different activity assumptions.


### Placement observations

The [blocking cached run](../results/asic/cached-power.log) converged at global placement overflow 0.099191. The resizer found 23 slew and 168 capacitance violations and 464 long wires, inserted 863 buffers and resized 26,478 instances. Detailed placement reported 173,979 µm² and 25% utilization, compared with the initial mapped 139,386 µm². These are different stages. Do not use one design's placed area against another design's mapped area.

The [gated rolling log](../results/asic/gated_rolling-power-match.log) reported +1.5749 ns setup and +0.0020 ns hold with no wires and an ideal clock. The extended [endpoint audit](asic/audit_endpoints.py) accounts for its 1,818 warning bits through 28 × 64 tied write masks and 13 constant bits on each of two index outputs. It also verified 28 independent SRAM gate outputs and 5,690 flops on the primary clock. Clock propagation and extracted timing remain necessary.
