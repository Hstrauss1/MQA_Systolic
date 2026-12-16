# Floating-point PE and memory contention

15 December 2026 · Local revision based on ddf5b18

**Follow-up** · [Wider PEs, area budgets and memory sensitivity](width.md) and [connected rows with stationary KV](linked.md) extend the serial baseline below.

**The serial implementation is compute-limited.** It needs 527 cycles between consecutive score and state updates in the five-stage exponential configuration. The previous 16-MAC array projection assumed an eight-cycle issue interval. The new PE establishes a numerical and cost baseline. The earlier performance projections require a different datapath.

## What changed in the scheduler results?

The [contention study](contention.md) changes bandwidth between 128 and 512 B/cycle during execution, including during individual DMA transfers. The previous 8.97% result held bandwidth constant within each job. The new test compares the probe with the best static policy for each hardware configuration, prompt length and contention period, chosen in hindsight without knowing starting phase. Each phase grid contains 384 jobs.

| Full oscillation period, cycles | Primary phase grid | Shifted phase grid |
|---:|---:|---:|
| 1,024 | −4.76% | −4.80% |
| 65,536 | −5.18% | −5.30% |
| 1,048,576 | −3.24% | −4.23% |
| 16,777,216 | +8.05% | +8.17% |
| All periods | −0.99% | −1.25% |

Positive values indicate fewer cycles. The probe took 412,370,482 cycles across both grids versus 407,790,865 for the static comparison, a **1.12% penalty**. At the longest period only three of 192 probe jobs saw any change in service rate. Against the weaker best fixed policy per hardware profile, the probe lost 0.07% and 0.65% on the two grids. The worst per-job penalty against perfect phase knowledge was 59.45%. The square wave is synthetic. No real co-tenant trace was used.

## Implemented arithmetic

[attention_pe.v](rtl/attention_pe.v) handles one head and one unmasked key per transaction. It widens 128 FP16 query/key pairs and serially accumulates their products in FP32. After scaling by 1/√128, it computes the updated maximum and a single exponential of the smaller score minus the larger. The other coefficient is exactly one. It updates the denominator, then consumes 128 pairs of prior FP32 numerator and FP16 value elements. One multiplier and one adder are shared across phases. The caller stores the state, skips masked keys, marks the first valid key and normalizes the final numerator by the denominator.

The [add and multiply units](rtl/fp32.md) round separately to nearest even, treat binary32 subnormal inputs as zero and flush binary32 subnormal outputs. The FP16 input converter supports subnormals. The [exponential](rtl/exp.md) uses fixed-point range reduction, a 128-segment polynomial table and either combinational logic or five registered stages. Inputs to the PE must be finite. There is no integrated output divider, cache, packet router or inter-PE network.

**Verification.** The two RTL variants matched bit for bit in Icarus, including forced stalls and reset recovery. Each ran 278 transactions, representing 139 distinct token updates replayed with and without stalls. All 128 numerator lanes, score, maximum and denominator were compared for every prefix. The largest absolute error after software normalization was **8.872 × 10⁻⁷** against dense FP64 attention. The highest raw score error was 0.0731 in the extreme half-range test. The checks use both relative and absolute tolerances. The longest tested sequence was 65 tokens. These are sampled checks.

The arithmetic unit tests passed 252,304 input pairs per adder and multiplier in the extended run. Both exponential variants agreed on 101,238 inputs. The largest observed exponential error on the normal output range was one FP32 ULP. All 29 Python regression tests passed.

[Numerical results](../results/pe/numerics.csv) · [PE testbench](rtl/tb_attention_pe.sv) · [Dense reference](rtl/check_pe.py)

## Area and timing estimates

Mapped with Yosys 0.71 and ABC using the [Nangate45 typical Liberty library](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/master/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib) at 1.10 V and 25 °C. [OpenROAD describes this library](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/master/flow/platforms/nangate45/README.md) as a non-manufacturable research platform. External load is 5 fF per output and input/clock slew is 30 ps.

| Design | Mapped cells | Registers | Cell area, µm² | Longest register path | Reciprocal |
|---|---:|---:|---:|---:|---:|
| Direct exponential PE | 15,048 | 396 | 18,524 | 5.993 ns | 167 MHz |
| Five-stage exponential PE | 15,663 | 726 | 19,938 | 4.015 ns | 249 MHz |
| Adaptive controller | 4,777 | 586 | 7,507 | 2.352 ns | 425 MHz |

The reciprocal column expresses a nominal ceiling from the modeled register path. It is not a clock achieved in hardware. The critical register path moves from the exponential input to its coefficient register in the direct design to the state machine through the denominator update in the pipelined design. The controller and PE were mapped separately.

The [mapping script](rtl/map_cells.py) emits flattened cell netlists. The [load repair and estimation script](rtl/estimate_cells.py) checks area against Yosys, inserts a BUF_X2 at each overloaded internal driver and reruns [Liberty path analysis](rtl/timing.md). Two buffers were added to the direct design and one each to the pipelined PE and controller. Their area is included. All three buffered timing runs reported zero unsupported cells, overloads and clipped table lookups. Functional tests are at RTL. No gate-level equivalence proof was run.

The Python path estimator propagates rising and falling arrivals and slews through the mapped cells, including pin loads, clock-to-Q and setup. It is an independent approximation. There is no signoff static timing, placement, routing, clock tree, skew, uncertainty, hold analysis or multi-corner check. Area excludes SRAM, I/O, physical overhead and the host predictor. The earlier scheduler experiment's generic count came from an unmapped flow.

[Area and timing CSV](../results/pe/estimates.csv) · [Direct paths](../results/pe/direct_timing.json) · [Pipelined paths](../results/pe/pipe_timing.json) · [Controller paths](../results/pe/ctrl_timing.json)

## Consequences for a full array

* **Latency.** With ready held high, completion appears after 521 cycles for the direct PE and 526 cycles for the pipelined PE. The separate completion handshake gives 522 and 527 cycles between starts. Multiplying by estimated periods gives 3.13 and 2.12 µs per head/key update. Pipelining the exponential costs 7.64% extra cell area and implies 1.48× nominal throughput. A shared system clock, wires or memory stalls can change this comparison.
* **Replication.** A direct multiplication of the pipelined PE cost by 32 × 512 gives 326.7 mm² of logic. The 64 × 2,048 case yields 2,613 mm² before memory or wiring. These are illustrative replication costs for the serial unit, not floorplans or estimates for the 16-MAC architecture. Replicating one full exponential per token position deserves particular scrutiny.
* **Cadence sensitivity.** The [follow-up experiment](../analysis/experiment_pe_budget.py) substitutes 527 cycles for the minimum issue interval with one lower MAC, 32 heads, 512 columns, 16 banks and 8 MiB of carry SRAM. It keeps the analytical fill model. Across three lengths, four interference periods and eight phases, spill won **96 of 96**. It took 405,322,558 cycles versus 690,480,876 grouped and 791,694,427 hybrid. The adaptive policy always chose spill and paid 411 additional cycles in aggregate, including phase effects. This is a sensitivity test. It does not simulate a connected RTL array.

[Cadence results](../results/pe/cadence.csv) · [Primary contention grid](../results/contention/summary.csv) · [Shifted grid](../results/contention/shifted_summary.csv)

## Next hardware experiment

The numerator loop alone uses 384 cycles. Test a shared pipelined exponential with multiple independently scheduled query states and 4, 8 and 16 parallel value lanes. Include accumulator storage, SRAM ports and actual initiation intervals in the area comparison. Revisit adaptive scheduling only where the measured throughput shifts the bottleneck back to memory. The present evidence supports a crossover study and rules out a general claim of improvement from the initial bandwidth probe.

## Reproduce

Use Python 3.10+, NumPy, Icarus Verilog with SystemVerilog support and Yosys with ABC from the repository root. Save the linked library at `results/pe/cells.lib` with SHA256 `8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1`. On this Windows installation append `--windows-library ..\mqa-systolic-review\iverilog\Library` to the Icarus commands. Local synthesis used Node WASI with `--node-wasi ..\mqa-systolic-review\yosys.cjs` on the mapping command. The normal path invokes native Yosys. Generated artifacts are under the Git-ignored results directory.

```powershell
python -B -m unittest discover -s analysis -p "check_*.py"
python -B analysis/experiment_contention.py
python -B analysis/experiment_contention.py --shift
python -B experimental/rtl/check_fp32.py --random 125000
python -B experimental/rtl/check_exp.py
python -B experimental/rtl/check_exp_pipe.py
python -B experimental/rtl/check_pe.py
python -B experimental/rtl/map_cells.py
python -B experimental/rtl/estimate_cells.py
python -B analysis/experiment_pe_budget.py
```
