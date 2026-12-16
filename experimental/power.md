# PE switching and leakage experiment

**Follow-up** · [Cell-internal switching](internal-power.md) significantly increases these subtotals. The [connected implementation](linked.md) includes local register storage and tests word clock gating. Use the comparisons below to inspect the individual energy terms.

This is a pre-layout estimate of selected energy terms for **one query head updating its state with one key**, averaged over six keys. The totals cover mapped logic pin loads, a specified external pin load, and nominal leakage. They cannot establish accelerator energy efficiency.

## Selected results

Overlapping the sum with the next multiply cuts the four-lane initiation interval from 146 to 115 clocks and reduces the subtotal by 16.7% on the short trace and 14.1% on a second trace. Both mappings match dense FP64 within the test tolerance. Eight overlapping lanes finish faster but cost slightly more energy per key in both traces.

| Design | Clocks/key | Period (ns) | Charging (nJ) | Leakage (nJ) | 6-key nJ/key | 24-key nJ/key |
|---|---:|---:|---:|---:|---:|---:|
| w1 | 527 | 4.030 | 1.940 | 0.931 | 2.871 | 2.971 |
| b4 | 146 | 4.200 | 1.660 | 0.575 | 2.235 | 2.309 |
| c4 | 115 | 4.178 | 1.414 | 0.448 | 1.863 | 1.984 |
| b8 | 86 | 4.305 | 1.683 | 0.596 | 2.279 | 2.342 |
| c8 | 71 | 4.324 | 1.459 | 0.490 | 1.949 | 2.055 |

Charging includes data, I/O and clock pins. Charging and leakage columns show per-key costs on the six-key trace. Both query seed and context length vary between traces, so this test does not isolate either effect.

## Reproduce and audit

From the repository root, after generating the buffered PE mappings and local Nangate45 typical library, run with Python and NumPy, with assertions enabled.

```powershell
python -B experimental/rtl/power_pe.py w2 w4 pipe direct b2 b4 w1 b8 w8 w16 b16 --keys 6 --seed 2323
python -B experimental/rtl/power_pe.py --append c1 c2 c4 c8 c16
python -B experimental/rtl/power_check.py
python -B experimental/rtl/power_repeat.py
```

The first command reads `results/pe/cells.lib`, `results/pe/{pipe,direct}_buffered.json` and `results/width/*_buffered.json`. It replaces [estimates.csv](../results/power/estimates.csv). For incremental runs, `--append` retains other designs. Each compressed CSV records the Yosys bit ID, driver type, summed input pin load in fF, external output pin count, total edges and rising edges. The third command independently sums these files and verifies per-net edge bounds, clock activity, cycle counts, output widths and each reported energy term. It writes [sensitivity.csv](../results/power/sensitivity.csv).

The last command repeats b4, b8, w1, c4 and c8 with a second synthetic query over 24 keys (seed 2178). It checks all arithmetic prefixes and fixed clock and leakage costs, then reports the activity sensitivity in [repeat.csv](../results/power/repeat.csv). This repeat stores aggregate counts only.

## Workload and checks

* One random Gaussian query, six keys and six values, each with 128 components cast to binary16. The experiment streams Q and K, then updates the binary32 vector numerator, maximum and denominator. Inputs hold their values between transfers. Receivers stay ready. Three reset edges precede measurement. Activity starts at reset release and ends immediately before the last done edge updates state. All measured cycles charge all clock pins.
* The simulator evaluates the mapped Liberty Boolean functions once in topological order per cycle, then updates all positive-edge DFFs together. It checks the score, maximum, denominator and all 128 numerator values against independent dense FP64 attention at **every prefix** with absolute tolerance 3e-5 and relative tolerance 2e-5. This is a test of the exercised traces. State starts at zero and no unknowns or gate hazards are modeled.
* Each transaction lasts `128/QK_lanes + (QK_lanes - 1) + 384/UV_lanes + 15` cycles including start and completion. Direct exponentiation uses 10 in place of 15. The width sweep uses w1 as its single-lane baseline. w designs widen the vector path, b designs widen both. The c variants overlap the sum with the next multiply, substituting `256/UV_lanes + 1` for the vector term `384/UV_lanes`. The separate pipe and direct mappings test the exponent pipeline.

## Energy accounting

At the library typical corner (1.1 V, 25 °C), each settled 0→1 transition draws `C[fF] × V² / 1000` pJ. Separate terms cover cell-driven sink pins, primary data/control input sink pins, and an additional 5 fF per output bit. The external circuit supplies input pin charging. Clock energy counts one rising edge per cycle on each DFF CK pin. The nominal leakage term sums the library's per-cell `cell_leakage_power` in nW and multiplies by `period[ns] × cycles / 10^6` to obtain pJ. Each total is divided by six keys.

The per-design period comes from the [register-to-register setup estimate](rtl/timing.md). No external timing budget is assumed. A second comparison holds all periods at the slowest estimate rounded up to a whole nanosecond. Only leakage changes in that calculation. For example, direct and pipe are close at their individual periods (2.936 and 2.917 nJ/key). At 6 ns, direct has a smaller subtotal (2.937 versus 3.382 nJ/key).

## Memory and interpretation

A steady-state update transfers 520 B of FP32 state in each direction and 768 B of FP16 Q/K/V, totaling 1,808 B of payload per key. This excludes the optional 4 B score and handshakes. The first state read can be elided. Physical traffic depends on local retention, broadcast and reuse. For b4 the 2.235 nJ/key subtotal equals an extra 0.269 pJ/bit on state traffic alone, or 0.155 pJ/bit on all payload. These are break-even costs, with no assumed memory technology. No traffic surcharge enters the estimates.

Cell-internal dynamic energy, short-circuit current, glitches, wiring, clock distribution, state-dependent leakage, placement, stalls, array communication, buffers outside the PE, memory and the final division remain unpriced. Six synthetic keys include a high proportion of first-key initialization. Small differences can reverse with workload, timing margins or physical design. A full power claim needs representative traces, timed back-annotation, routed parasitics, characterized cell-internal and clock power, and matched SRAM and transport costs.
