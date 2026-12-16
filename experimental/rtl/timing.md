# Mapped path estimates

The [buffered estimates](../pe-results.md) supersede the initial mapping numbers below. The original measurements remain here to document the load issues.

[liberty_paths.py](liberty_paths.py) estimates maximum data path delays for a flattened, single-clock Yosys netlist using the Nangate typical nonlinear delay tables at 1.10 V and 25 °C. These are pre-layout, cell-only estimates. Routing and clock distribution remain unknown.

## Results for the initial mappings

The inputs and clock have 30 ps slew. Each output has 5 fF external load. All delays below are in ns. R denotes a register, I a primary input and O a primary output.

| Netlist | Cells | Registers | R → R | I → R | R → O | I → O | R → R logic stages |
|---|---:|---:|---:|---:|---:|---:|---:|
| ctrl.json | 4,776 | 586 | 2.352 | 1.503 | 0.751 | 0.453 | 40 |
| direct.json | 15,046 | 396 | 6.019 | 3.822 | 0.190 | 0.191 | 131 |
| pipe.json | 15,662 | 726 | 4.015 | 3.707 | 0.198 | 0.198 | 83 |

**One stage on the direct PE's longest R → R path exceeds the load table.** Its delay could be underestimated. Two drivers in that design exceed their specified maximum, at 13.77 and 19.47 fF against 11.48 fF. The controller and pipelined PE each have one overloaded driver. Neither selected R → R path in those two designs uses a clamped table entry.

At the default load, the controller, direct PE and pipelined PE respectively have 14, 181 and 16 out-of-range lookups. All are high loads. Those counts include repeated evaluation of the same net for different arcs, transitions and launch classes. No cells were unsupported in these mappings. Every register data input and every primary output was reachable from at least one register. Varying output load from 2 to 20 fF left these three R → R maxima unchanged. The pipelined PE's R → O maximum increased from 0.189 to 0.274 ns.

## Run

From the repository root, supply the mapped JSON and the same typical Liberty file used for mapping. Generated inputs under results are local artifacts.

```powershell
python -B experimental/rtl/liberty_paths.py results/pe/cells.lib results/pe/ctrl.json
python -B experimental/rtl/liberty_paths.py results/pe/cells.lib results/pe/direct.json
python -B experimental/rtl/liberty_paths.py results/pe/cells.lib results/pe/pipe.json --load-ff 20 --slew-ps 30
```

The JSON report includes the selected launch and capture pins, gate counts, delay components, endpoint coverage by launch class, clipping and maximum-capacitance violations. Unsupported cells or arcs terminate the run. An absent path class has a null result.

## Method and checks

1. Read the top module and skip library black boxes and Yosys scope metadata. Sum scalar input pin capacitances on each net with the requested external load on each primary output.
2. Start input arrivals at zero. Launch each Q or QN using its clock-to-output delay and transition tables. Walk the combinational graph in topological order. Track rising and falling arrivals separately for each origin class. Apply timing sense to select input edges and consider both for non-unate arcs.
3. Interpolate cell delay and output slew bilinearly at the incoming slew and output load. Clamp at table edges and report exceptions. At a register D pin, add setup interpolated by data slew then clock slew. No external input or output timing budget is imposed.
4. A two-flop cascade plus a separate inverter checked all four classes at 1.17378 ps input and clock slew and 0.365616 fF output load. Independent arithmetic from the first two table columns gave 0.11699963 ns for the critical register path, including the second flop's 1.140290 fF data pin. The script matched this and the three direct table values within 1e-10 ns. A synthetic 2×2 grid also checked interpolation, knots and clipping.

The parser targets these Nangate templates, positive-edge DFF_X1 and DFF_X2, and scalar combinational cells. It retains the slew of the latest arrival per edge and origin. Another arrival with a slower transition could dominate downstream. Conditional arcs are considered without sensitization. The model omits wire delay, parasitics, clock skew, uncertainty, hold, process corners and timing exceptions. Resolve overloads and check constrained, placed and routed designs with a static timing tool before claiming a clock rate or a throughput advantage.
