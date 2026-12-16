# Internal switching energy of the mapped processing element

This sensitivity experiment adds **cell-internal dynamic energy** to the [pin charging and leakage estimate](power.md). Every total is a pre-layout model for one mapped PE or linked column. It excludes routed wires, a clock distribution network, glitches, memory outside the mapped design, external drivers and final normalization.

## Standalone results

At 30 ps, including internal energy more than doubles the six-key estimate for every design below. With a single arithmetic lane the clock runs for 400 cycles per key. Additional lanes reduce the number of cycles, but also increase the number of clocked registers. Four and eight lanes are close enough to require routed measurements before selecting one for energy.

| Lanes | Clocks/key | Prior estimate | Internal CK | All internal | 6-key subtotal | 24-key subtotal |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 400 | 2.433 | 2.049 | 3.379 | 5.813 | 5.978 |
| 4 | 115 | 1.863 | 0.951 | 2.137 | 4.000 | 4.225 |
| 8 | 71 | 1.949 | 0.883 | 2.147 | 4.096 | 4.294 |
| 16 | 55 | 2.235 | 1.140 | 2.442 | 4.676 | 4.891 |

Energy columns are nJ per update. The first four energy columns refer to the six-key trace. Internal CK is part of all internal energy. The 24-key subtotal uses a separate query and counts all corresponding terms. At four lanes on six keys the nominal 4.000 nJ estimate shifts to 3.978–4.068 nJ for 15–60 ps slew, 3.970–4.029 nJ for alternative input orders, 4.004 nJ for late D activity and 3.972 nJ if unloaded outputs are omitted. These are separate deterministic sensitivities with no statistical confidence interpretation.

## Linked column results

With register buffering and a common 5 ns period, the eight-lane column uses **22.9% less modeled energy per active slot** than the four-lane column and takes 32.9% more mapped cell area. Its shorter schedule reduces clocked register-cycles from 882,510 to 604,423 per slot. This reverses the width ranking seen in the standalone experiment. The two experiments also change workload and clock period, so the comparison across experiments does not isolate the cost of buffering.

| Design | Registers | Mapped area (µm²) | Base | Internal CK | All internal | Active subtotal | Masked subtotal |
|---|---:|---:|---:|---:|---:|---:|---:|
| [link4](../results/power/internal/link4.csv) | 7,674 | 95,662 | 3.875 | 6.215 | 7.886 | 11.761 | 11.812 |
| [link8](../results/power/internal/link8.csv) | 8,513 | 127,151 | 3.249 | 4.259 | 5.815 | 9.065 | 9.124 |

All energy values are nJ per slot at 30 ps. Only the last column uses masked inputs. Summing direct clock pin charging and internal CK energy gives 61.5% of link4 and 54.7% of link8 active energy. The full-column estimate changes little under masking. Both columns still clock the state buffers and switch internal logic. Uniformly masked and uniformly active streams are two separate stimuli. They do not quantify the energy of boundaries in an alternating mask pattern.

## Clock opportunities

The [conditional clock calculation](../results/power/internal/clock.csv) enumerates all eight combinations of old Q, sampled D and next D on one DFF_X1. At 30 ps, CK pin charging contributes 1.14908 fJ per period. Including hidden clock power gives 5.488–11.473 fJ per period over all eight cases. A genuinely stationary payload bit consumes 8.162–8.203 fJ per period. Multiply the stationary range by the number of clocked but unchanged payload bits and the number of skipped clock periods for a first estimate of clock savings. Only gate groups whose updates can be safely suppressed. Clock-gate cells, enables, timing impact and changes to D activity would need implementation and measurement.

## Reproduction

Use Python with NumPy and assertions enabled. Generate the buffered mappings, prior PE activity and linked traces first. Run from the repository root.

~~~powershell
python -B experimental/rtl/power_internal.py c4 c8 c16 c1
python -B experimental/rtl/power_internal.py link4 link8
python -B experimental/rtl/power_internal_clock.py
python -B experimental/rtl/power_internal_check.py -v
~~~

When the original linked baseline CSVs are absent, add the --save-linked option to the second command to emit those files during replay. The optional export uses the same inputs, estimate function and schema as linked_power.py.

The simulator writes a [summary per design](../results/power/internal/) and a corresponding CSV ending in _parts.csv with cell-type, pin-category, energy and event counts. Each design runs independently. The script reads the local typical Nangate45 library, rejects unsupported table forms and fails on missing or ambiguous single-input arcs. For the six-key runs it compares every replayed net’s rise and toggle counts against the earlier compressed activity traces. It also checks every prefix against dense FP64, all captured Q transitions against sampled D, total charged output events against the net trace, and the two clock edges per register per cycle.

All 11 unit and result checks passed, including exhaustive input-order enumeration for four small logic cells and reconstruction of the summary energies from all six detail files. The 24-key repeats have maximum absolute error below 2.34 × 10⁻⁶. Active linked errors are below 8.66 × 10⁻⁷, and masked states match bit for bit.

## Interpretation of Liberty data

The typical library uses 1.1 V at 25 °C. The [Nangate INV_X1 databook](https://www.cs.upc.edu/~jpetit/CellRouting/nangate/Front_End/Doc/Databook/Cells/INV_X1_NangateOpenCellLibrary_typical_typical.html) gives dynamic values in µW/GHz. One µW per GHz corresponds to one fJ per edge. The [DFF_X1 databook](https://www.cs.upc.edu/~jpetit/CellRouting/nangate/Front_End/Doc/Databook/Cells/DFF_X1_NangateOpenCellLibrary_typical_typical.html) tabulates output and input power separately. The DFF CK-to-Q rise entry at minimum slew and load is 4.36 µW/GHz, matching 4.357977 fJ in the local file. Its CK fall input summary at minimum slew is 5970.75 nW/GHz, matching 5.97075 fJ from averaging the four local hidden values. The hidden table entries and output entries therefore use the same fJ scaling. Raw values can be slightly negative and are summed with their signs. Do not multiply these energies by voltage squared again.

Each output load includes all mapped sink pin capacitances and 5 fF per external output. Rising and falling input slews propagate separately by taking the maximum output slew among permitted NLDM timing arcs for each direction. Negative-unate arcs invert polarity. Non-unate arcs allow both polarities. Flip-flops launch on clock rise. For dynamic lookup, the actual changed input polarity selects its propagated slew and the output polarity selects the rise or fall power table. Scalar, linear hidden and bilinear output tables clamp to the characterized domain. Primary inputs and the direct clock use a common 30 ps slew, with 15 and 60 ps sensitivity. Only internal power changes in this sweep. Base periods, capacitances, functional traces and leakage stay fixed.

## Conditional arcs and timing assumptions

* For a combinational cell, first enumerate every possible one-input transition that toggles its Boolean output. The related pin and all other pin values must select exactly one matching Liberty condition. The replay charges one event per settled output edge. If several inputs change in one cycle, an exact recursion over all equally likely local input orders assigns the last transition to the final output value. This is an attribution assumption. Earlier hazards are discarded. The minimum and maximum alternative event charges show sensitivity to the choice of related pin and condition. They cannot bound glitches or guarantee jointly realizable orders across cells.
* Each flip-flop incurs hidden CK rise and fall events even with no Q activity. At the rising edge the condition uses the sampled D and old Q and QN. A change in Q also charges both CK-related outputs according to their respective loads, including unloaded complementary outputs clamped to the minimum load. An alternative removes all zero-load output events to expose possible shared-output attribution error. A second alternative moves the settled D transition from the high to the low clock phase. It changes both the D hidden condition and the sampled CK fall condition. The two phase scenarios are mutually exclusive.
* Each measured period runs between consecutive settled snapshots. The first snapshot is the last unmeasured sample. Logic inputs and D changes are idealized as instantaneous between stable vectors. No propagation-time simulation is performed. The library provides no separate hidden input tables for the combinational cells used here. Input activity without a settled combinational output edge earns no added energy there.
* For standalone c designs the traces are identical to the earlier six-key run (seed 2323) and 24-key repeat (seed 2178), with leakage at each register-to-register period. The linked cases use one warm-up slot followed by 12 changing queries with stationary K and V and 16 earlier keys of input state (seed 312). They use a fixed 5 ns leakage period. A masked slot forwards input state, with the same clock activity as an active slot. The linked design includes mapped register storage. A register-buffered column cannot stand in for an SRAM or an entire array.

## Reading the output

All energy fields in the summary are pJ per key or linked slot. The internal term adds combinational outputs, hidden clock and data events and Q/QN events. The subtotal combines this term with the previous load-charging and nominal leakage estimate. The low-phase, minimum-arc, maximum-arc and omit-unloaded alternatives are each **whole subtotals** with one perturbation. The negative energy field is already included. Detailed CSV energy fields are fJ over the complete trace. To recover the nominal internal estimate, sum logic, Q, QN, CK_high and D_high, then divide by 1,000 and the number of measured slots. Replace both high categories with their low counterparts for the alternate phase. Fractions of events arise from input-order weighting. The slew-table clip count covers static timing-table queries, while power-table clips are weighted dynamic event counts.
