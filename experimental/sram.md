# A single-port SRAM implementation for the linked processing element

The optional **SRAM=1** path in [linked_pe.v](rtl/linked_pe.v) and [linked_array.v](rtl/linked_array.v) replaces the 6,144-bit Q and U payload of every buffered head and column. The default remains the register implementation. The first column has no payload buffer. Metadata and the separate shared stationary K/V store remain registers. This experiment supports four or eight lanes. SRAM takes precedence over the optional word clocks.

## What changed

| Metric per buffered PE | Four lanes | Eight lanes |
|---|---:|---:|
| Single-port banks | 3 | 4 |
| Payload / physical capacity in bits | 6,144 / 6,144 | 6,144 / 8,192 |
| Mapped DFF count, before → after | 7,674 → 1,849 | 8,513 → 3,009 |
| Mapped standard-cell area, µm² | 47,495.364 | 81,768.400 |
| SRAM abstract area, µm² | 6,855.960 | 9,141.280 |
| Total area, µm² | 54,351.324 | 90,909.680 |
| Prior register design, µm² | 95,662.378 | 127,151.458 |
| Estimated area reduction | 43.18% | 28.50% |
| Register → register, ns | 4.272 | 4.130 |
| SRAM → register, ns | 4.064 | 4.079 |
| Register → SRAM, ns | 1.841 | 2.176 |
| Full-port clocks per slot | 115 | 71 |

The [mapped area report](../results/sram/area.csv) combines a fresh flattened Yosys/ABC map of the surrounding logic with explicit LEF macro footprints. The single-port blackboxes survive synthesis. Adding their area is essential because the standard-cell stat report leaves their cost unknown. The same load repair rule as the register design adds two and eight buffers respectively. The netlist checks count all mapped cells and all banks.

### Macro source and scope

The public [OpenROAD Nangate45 Liberty](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45/lib/fakeram45_32x64.lib) and [LEF](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45/lef/fakeram45_32x64.lef) are pinned to the same commit. The fetch script verifies both SHA-256 hashes and checks data widths, directions, timing, VDD/VSS and agreement between the 36.860 × 62.000 µm LEF footprint and Liberty area. [Nangate45 enablement notes](https://github.com/ABKGroup/NanGate45-Synopsys-Enablement/blob/main/NanGate45/README.md) explain the use of bsg_fakeram because the platform lacks a production memory compiler. **These are synthetic physical-design abstracts.** No bitcell layout, silicon characterization, manufacturing model or signoff is claimed.

The [test model](rtl/sram_model.sv) specifies a rising-edge synchronous 32 × 64 one-port memory with active-high chip and write enables and a full all-ones write mask. Pin polarity and disabled behavior are explicit integration assumptions because the abstract views alone do not supply a complete executable functional contract. The model drives unknown data after idle or write cycles and returns read data after 188 ps. Replace the wrapper contract and timing views together if a target compiler differs.

### Access schedule

* The [payload controller](rtl/payload_sram.v) starts reading Q word zero on the start handshake. Even and odd Q beats occupy opposite banks. Each accepted Q beat writes its own location while reading the next location on the other bank. A holding register protects the response if Q stalls.
* At four lanes, the first two banks pack alternating Q beats in their upper halves and alternating low U halves in their lower halves. The third bank contains all 32 high U halves. At eight lanes, the upper half of each bank contains one stripe of alternating Q beats. The lower halves provide four parallel 64-bit words of U. Eight addresses in each bank remain free.
* The first U read occupies the edge after the final Q transfer. Each accepted U beat prefetches its successor. The overlapped PE provides at least two cycles between U inputs. A return register holds data over stalls. A simultaneous output handshake after a bubble defers the conflicting incoming write by one edge. A simulation assertion checks that this one-entry queue never overflows. No read-during-write behavior is needed.
* Each slot uses 96 reads and 96 writes per buffered PE, including masked and empty slots. Assertions check exact per-bank counts, collisions and the two-cycle U read contract. Changing the downstream PE schedule requires rechecking these invariants.

### Numerical and timing evidence

The [four-lane](../results/sram/l4_checks.csv) and [eight-lane](../results/sram/l8_checks.csv) tests compare the SRAM and register RTL with identical inputs. All 32 pairs produced identical complete state payloads and cycle counts over 520 head-state results in a two-head, three-column array. The largest normalized absolute error versus dense FP64 was 4.03 × 10⁻⁷ or less. The campaign includes a mid-transaction reset, random backpressure, ties, late maxima, causal masking, partial tiles, multiple passes and ports down to one FP16 word per head per clock.

The [timing estimator](rtl/sram_paths.py) propagates separate input, register and SRAM launch classes. It uses 30 ps external and clock slew, 5 fF output loads, per-pin Liberty fanout, scalar 188 ps macro clock-to-Q, 50 ps setup and the output transition table. All macro outputs drive less than the 5 fF minimum sample, so both edge slews clamp to 9 ps (384 and 512 lookups). No standard-cell lookup clipped. These are single-column setup estimates. The model omits inter-column wire load, hold checks, clock skew, corner variation and physical routing. The 5 ns working period needs physical validation.

The [budget calculation](../results/sram/budgets.csv) fits 327 four-lane or 197 eight-lane columns at 32 heads and 580 mm², including the previous K/V broadcast buffer allowance. These are optimistic area bounds. The designs would contain 31,296 and 25,088 individual SRAM macros respectively. Floorplan halos, blockage, clock trees, power delivery, routing and off-array storage compete for area. The calculation alone cannot establish a buildable full-array depth.

### Macro energy only

The [pin replay](rtl/tb_sram_trace.sv) uses the same seed 312 and 12 measured slots as the linked experiment after one warm-up slot, with changing Q and prior numerator states. Every read is compared against the previous slot. At 5 ns and 1.1 V, the [macro-only estimates](../results/sram/cost.csv) are 1.276 nJ/slot at four lanes and 1.051 nJ/slot at eight lanes. The unconditional clock arcs and direct clock pin charging account for 1.045 and 0.860 nJ. Synthetic macro internal energy is 1,498.65 fJ per clock edge and 14.987 fJ per other input transition. Input pin charging counts rises at 25 fF for clock and 5 fF for other signals. Nominal leakage is 78.5249 µW per bank. Output net charging, wrapper logic and the rest of the PE are excluded. The uniform scalar tables do not establish physical access energy or full-PE energy savings.

## Reproduce

Run from the repository root with Python, NumPy, Icarus, Yosys/ABC, the same standard-cell library in results/pe/cells.lib, and the register baseline results in results/linked. The first command fetches missing pinned macro views only. To use already downloaded files offline, omit --fetch.

~~~powershell
python -B experimental/rtl/sram_cost.py --fetch
python -B experimental/rtl/check_sram.py
python -B experimental/rtl/map_sram.py
python -B experimental/rtl/sram_paths.py
python -B experimental/rtl/sram_audit.py
~~~

For the local Windows tools, append --windows-library ../mqa-systolic-review/iverilog/Library to both simulation commands and --portable ../mqa-systolic-review to map_sram.py. Synthesis uses [sram_blackbox.v](rtl/sram_blackbox.v). Simulation uses sram_model.sv instead. Both flows compile payload_sram.v before linked_pe.v.
