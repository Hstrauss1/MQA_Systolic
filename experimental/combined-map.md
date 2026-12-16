# Block-merge PE with single-port SRAM

This mapping covers one [block_sram_pe](rtl/block_sram_pe.v) for head dimension 128, 32 keys per block and either four or eight arithmetic lanes. The design stores the current block’s 128 FP32 numerator elements in 64-bit stripes. A separate two-bank store holds the running merged numerator. Maxima, denominators, merge pipeline and staging registers remain standard cells. This design has a serial input and scalar result stream. It is distinct from the [linked column](sram.md) with buffered Q and U.

## Matched implementation cost

**At equal storage technology, block merging adds 51.48% area at four lanes and 29.64% at eight lanes.** Both designs use the same key processing datapath, local synchronous SRAM organization and 128-word scalar output protocol. The [serial baseline](rtl/block_sram_serial.v) emits its local state directly. Its final update completion edge prefetches word zero and each accepted output requests the next word. Backpressure repeats the current address.

| Lanes | Variant | DFFs | Banks | Logic µm² | RAM µm² | Total µm² | Longest setup path ns |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Serial | 1,383 | 2 | 43,338.316 | 4,570.640 | 47,908.956 | 4.032 |
| 4 | Block | 2,110 | 4 | 63,431.158 | 9,141.280 | 72,572.438 | 4.049 |
| 8 | Serial | 2,097 | 4 | 73,321.570 | 9,141.280 | 82,462.850 | 4.225 |
| 8 | Block | 2,824 | 6 | 93,189.908 | 13,711.920 | 106,901.828 | 4.348 |

The extra merge machinery and total store cost about 24,500 µm² at both widths. The block version adds 727 flops and two RAMs at either width. Its longest estimated setup path increases 0.42% at four lanes and 2.91% at eight. See the [serial](../results/sram/combined/serial_area.csv) and [block](../results/sram/combined/area.csv) reports. Relative to the [same block implementation with register storage](../results/blockwise/asic/estimates.csv), replacing the numerator arrays with SRAM reduces area by 44.19% and 33.26% respectively. Comparing against a serial register design would mix storage savings with the overhead of merging.

The [cycle-by-cycle test](rtl/tb_block_sram_serial.sv) drives the serial register and serial SRAM implementations together using identical finite FP16 inputs. It checks every updated numerator beat, accepted prior state, completed maximum and denominator, handshake and emitted word. [Both widths passed](../results/sram/combined/serial_checks.csv) over 136 keys, 657 scalar transfers and a reset partway through one output stream per width. The tests exercised 318 and 154 simultaneous result writes and next input consumptions respectively. Stalled output data stayed stable over 89 and 93 cycles. Unstalled rows took 115 or 71 clocks per key plus 128 output clocks. This comparison validates serial storage equivalence. The numerical benefit and additional cycles of merging require the separate block tests.

## Reproduce

Use the same local Nangate45 typical library and macro views as in [the SRAM experiment](sram.md). The pinned OpenROAD [Liberty](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45/lib/fakeram45_32x64.lib) and [LEF](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/81a1a5bf6e18718e20945ebf44b687bebc7a966f/flow/platforms/nangate45/lef/fakeram45_32x64.lef) describe synthetic physical-design abstracts. They provide no foundry qualification.

~~~powershell
python -B experimental/rtl/map_combined_sram.py --portable ../mqa-systolic-review
python -B experimental/rtl/map_combined_sram.py --portable ../mqa-systolic-review --serial
python -B experimental/rtl/check_block_sram_serial.py --windows-library ../mqa-systolic-review/iverilog/Library
python -B experimental/rtl/audit_combined_sram.py
python -B experimental/rtl/map_combined_sram.py --timing-only
~~~

Omit the portable and Windows library options for native Yosys with ABC and native Icarus. Each mapping run writes logs, mapped JSON, RTL SHA-256 hashes, the actual synthesis command, timing reports and CSV summaries in [results/sram/combined](../results/sram/combined/). The final command repeats the block evaluation from the mapped netlists and checks for stale RTL inputs. Add --serial to reevaluate that variant.

## Scope

The script uses the same flattened Yosys/ABC flow and cell constraints as the register implementation. It checks the number of macros per store, independently sums standard-cell areas against Yosys and includes the additional load-repair buffers. Each surviving SRAM blackbox adds 2,285.32 µm². Four banks provide exactly the required 8,192 bits at four lanes. Six banks provide 12,288 bits at eight lanes because the current block needs a 256-bit word. The two 64-bit merged-state banks remain fully utilized.

Timing is an ideal-clock setup estimate, using 30 ps inputs, 5 fF output loads, mapped pin capacitance, 188 ps memory launch delay and 50 ps memory setup. The memory transition table starts at 5 fF. Lighter loads clamp to the 9 ps minimum slew. The analysis propagates register and memory launches separately and charges setup at every register or memory capture. Hold, routing, clock-tree overhead, floorplan, congestion, PVT variation and external path budgets remain open. These data describe the mapped ASIC processing element. FPGA placement or routing reports apply only to their respective FPGA configuration.

Every memory output was below the minimum tabulated load. The [block audit](../results/sram/combined/audit.csv) and [serial audit](../results/sram/combined/serial_audit.csv) reconcile all buffered cells and apply 10 fF extra load per memory output. That removes the memory slew clamps and changes the longest memory-to-register path by less than 1.4 ps. All four limiting paths stay register-to-register. This small response reflects a scalar, load-independent RAM clock-to-output delay in the model. A physical RAM and its routed wires may behave differently.
