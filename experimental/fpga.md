# FPGA placement and routing

[All PE summaries](../results/route/summary.csv) · [Path groups](../results/route/paths.csv) · [Full-width broadcast](../results/route/broadcast_wide.csv) · [Synthetic 45 nm estimates](combined-map.md)

I used [Yosys](https://github.com/YosysHQ/yosys) and [nextpnr-ecp5](https://github.com/YosysHQ/nextpnr) on a Lattice ECP5 LFE5U-85F, CABGA756, speed grade 8. One seed (7) per design. All eight row PEs completed placement and routing and passed a 25 MHz **internal register** constraint. Values are the estimated maximum frequencies after routing. They are sensitive to placement.

| One row PE | Lanes | MHz | TRELLIS_COMB | FF | 18 × 18 multipliers | DP16KD | Cycles at 2,048 keys |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serial, inferred memory | 4 | 26.27 | 8,066 | 1,192 | 26 | 2 | 235,648 |
| Block, inferred memory | 4 | 28.01 | 10,561 | 1,762 | 40 | 5 | 244,536 |
| Serial, banked | 4 | 26.37 | 7,961 | 1,321 | 26 | 6 | 235,648 |
| Block, banked | 4 | **27.29** | 10,609 | 1,986 | 40 | 12 | 244,536 |
| Serial, inferred memory | 8 | 26.09 | 13,540 | 1,778 | 42 | 2 | 145,536 |
| Block, inferred memory | 8 | 25.55 | 16,417 | 2,348 | 56 | 5 | 154,424 |
| Serial, banked | 8 | 25.91 | 13,624 | 2,035 | 42 | 10 | 145,536 |
| Block, banked | 8 | **25.45** | 15,744 | 2,700 | 56 | 16 | 154,424 |

The two banked block designs require 9.781 and 6.177 ms per 2,048-key row at the common 25 MHz clock. These times come from measured RTL cycles including the scalar drain, assuming continuous inputs and an always-ready sink. They exclude final division. Each instance handles **one query of one head**. The projected large ASIC arrays operate many PEs concurrently and use a different clock assumption.

For the banked designs, the [FPGA adapter](rtl/fpga_bank.v) maps full-word synchronous 1RW accesses onto FPGA block RAM. Inferred designs let synthesis choose storage. FPGA memory primitive counts include lookup tables used in the exponential datapath. The SRAM macros used in [ASIC mapping](combined-map.md) have a different physical implementation. No ASIC placement or routing was performed. The local Windows host had no OpenROAD, WSL distribution or Docker installation.

## What limits timing

For the four-lane corrected and banked PE, nextpnr estimates 36.641 ns on the longest register path, including 25.453 ns of routing. The path goes from the PE maximum register to an accumulator. For eight lanes it reports 39.287 ns with 27.111 ns of routing, from an index register to an accumulator. The two path reports point to the operand selection and arithmetic feeding the partial sums. Test a register boundary there and measure the effect on initiation interval. A faster clock alone can lose throughput if it adds bubbles.

The four-lane tops use 300 unconstrained package pins. The [eight-lane wrapper](rtl/route_wide.v) shares the query and value pins during mutually exclusive phases and uses 364. There are no board-specific pin assignments, external input and output delay constraints, physical device or measured power. The banked block input-to-register paths reach 32.90 and 34.89 ns. A board interface would require new constraints and verification. Text configurations are analysis artifacts and should not be used to program hardware.

## Broadcast experiment

[Source](rtl/kv_broadcast_probe.v) · [Single component](../results/route/broadcast.csv) · [Full bus](../results/route/broadcast_wide.csv)

The cached competitor needs to distribute the same key or value to every query column. The isolated probe uses a registered source, independently enabled receiving registers, a serial column mask and a parity observer. K and V use separate phases. Each full-width bus carries W binary16 components per cycle. The script checks actual synthesized receiver connections on **every source data bit** to catch accidental logic removal.

| Columns | Bus bits | FF | COMB | Routed MHz | Goal |
|---:|---:|---:|---:|---:|---:|
| 196 | 16 | 3,546 | 1,252 | 204.50 | 100 |
| 326 | 16 | 5,886 | 2,079 | 165.29 | 100 |
| 196 | 128 | 25,610 | 9,201 | 138.91 | 100 |
| 326 | 64 | 21,582 | 7,946 | 127.71 | 100 |

The full-width probes are limited by the parity observation logic. They give evidence that a registered stream can reach these sink counts in isolation. PE congestion, local fanout across 32 heads, simultaneous source refill, address control, mask setup, SRAM placement and full-array clocking remain open. Neither result establishes the 5 ns clock used by the separate ASIC projection. No extra exposed stalls can be inferred from a pipelined fabric's path latency alone.

## Reproduce

The Windows experiment ran the [YoWASP](https://yowasp.org/) distributions through [Node WASI](rtl/portable_tool.cjs). Each job uses its own scratch directory. A native Yosys and nextpnr-ecp5 can also be used by omitting `--portable`. The scripts keep ABC temporary files for compatibility with WASI. The reports accept a timing failure for inspection and separately flag whether the target was met. An incomplete route fails the audit.

```powershell
python -m pip install --target ../mqa-systolic-review/synth --no-deps yowasp-yosys==0.71.0.0.post1285
python -m pip install --target ../mqa-systolic-review/pnr --no-deps yowasp-nextpnr-ecp5==0.11.1.0.post826
python -B experimental/rtl/route_pe.py --portable ../mqa-systolic-review
python -B experimental/rtl/route_pe.py --audit
python -B experimental/rtl/route_broadcast.py --portable ../mqa-systolic-review
python -B experimental/rtl/route_broadcast.py --portable ../mqa-systolic-review --wide
python -B experimental/rtl/check_route.py
```

The [audit](rtl/check_route.py) checks all 12 completion logs, clock and utilization reports, and the critical-path sum against each maximum frequency. It records 44 path groups. Each text configuration has a SHA-256 in the path table. Per-design nextpnr JSON, logs and text configurations are in `results/route`.
