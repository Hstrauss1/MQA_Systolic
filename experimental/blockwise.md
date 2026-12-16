# Blockwise online attention in RTL

[block_attention_pe.v](rtl/block_attention_pe.v) wraps the existing [attention PE](rtl/attention_pe.v) for a single unmasked query and head dimension 128. It takes binary16 Q, K and V and emits an unnormalized binary32 vector, maximum and denominator. The RTL computes the dot products, per-key updates, rescalings and block merges. Python supplies input vectors and divides the final numerator by the denominator in FP64 for evaluation.

## Results

**Grouping keys in blocks of 32 reduced final maximum error by 71.2× on the tiny-weight input and 4.56× on rising scores.** Both widths passed the existing tolerance at every measured block boundary on those inputs. The dot-product cancellation failures persisted.

The following figures are the largest absolute component error in the final normalized output against FP64. The serial column uses the order-matched FP32 PE model. [Previous RTL tests](long-numerics.md) independently confirmed both long stress baselines. All block columns are integrated Icarus RTL measurements.

| Synthetic fixture | Keys | Serial C4 | Block C4 | Serial C8 | Block C8 |
|---|---:|---:|---:|---:|---:|
| Individually tiny tail weights | 4,096 | 3.97e-4 | 5.57e-6 | 3.97e-4 | 5.57e-6 |
| Increasing maximum at every key | 8,192 | 7.25e-6 | 1.59e-6 | 7.25e-6 | 1.59e-6 |
| Gaussian | 1,024 | 1.89e-7 | 4.85e-8 | 1.69e-7 | 3.01e-8 |
| Gaussian | 65 | 2.53e-7 | 2.88e-7 | 2.34e-7 | 2.36e-7 |
| Cancellation on channels 0, 4, 8 | 64 | 4.42e-2 | 4.42e-2 | 9.77e-8 | 1.71e-8 |
| Cancellation on channels 0, 1, 4 | 64 | 6.59e-8 | 1.78e-8 | 4.42e-2 | 4.42e-2 |

The tiny-weight case has one score of zero and all others at −196/√128. Failed final components fell from 124 to zero on both widths. The rising case increases logits by 1/(2048√128) per key and reverses the first component's sign halfway through. Failed final components fell from one to zero. On the 65-key Gaussian input both errors grew slightly, so grouping has no general accuracy guarantee. In the cancellation cases the FP16 operands create products 2²⁴, 1, −2²⁴. The targeted lane reduction loses the unit term before the block state is formed. A different dot reduction or higher accumulation precision would need separate evaluation.

The main audit covered 42 complete rows and 28,056 keys. All 166,530 words captured at block boundaries and 5,460 words captured from the final output port matched the independent FP32 model bit for bit. These totals count the final state both at the last internal boundary and at the external output. Tests exercised a singleton, exact and short blocks, back-to-back rows, an interrupted merge reset, random input gaps, output backpressure, a dominant last key and equal scores. Four-lane edge tests additionally covered block sizes 1 and 7. The synthetic data establish specific failure modes and regression coverage. They cannot determine model quality.

## Why chunking helps

A sequence of individually tiny weights can fail to change a large FP32 sum. A steadily increasing maximum can repeatedly round the factor applied to a large accumulator. Splitting a row into 32-key blocks lets the PE accumulate weights on a local scale before applying each block's adjustment to the global state. This is an implementation of the standard merge of partial softmax statistics. The exact arithmetic result is unchanged. The grouping changes finite-precision rounding.

For each block the wrapper starts the PE with an empty state. It copies the first completed block to the running state. For later blocks, call the state with the larger maximum H and the other L. In a tie the running state is H. The merge uses

```text
f = exp(m_L - m_H)
m = m_H
l = l_H + f * l_L
u = u_H + f * u_L     for each of 128 components
```

The multiply rounds before the add. A second [five-stage exponential](rtl/fp32_exp_pipe.v) computes the common scale. The merge reuses one FP32 adder for the score difference and the sums, with one dedicated FP32 multiplier. In a three-stage word pipeline it selects the pair, scales the lower term, then adds and writes the result. The original PE is idle during a merge.

## Interface and storage

Use `LANES=4` or `8` for C4 or C8. The same width is used for dot products and value updates. The default `BLOCK=32` can be any positive integer. A synchronous reset discards the in-flight row. State RAM has no bulk reset. The first key and first block bypass stale state.

1. Handshake `start_valid/start_ready` once per key. Assert `last` on the final key, including a singleton. The next accepted key after a completed row begins a new row.
2. Send 128/LANES Q and K beats together with `qk_valid/qk_ready`, then 128/LANES V beats with `v_valid/v_ready`. The low bits hold the first channel. Hold each beat stable until accepted.
3. The wrapper closes a block on `last` or a full block. After the final merge, accept 128 scalar `out_u` beats with `out_valid/out_ready`. The same `out_m` and `out_l` accompany every beat. `out_last` identifies the final component. The next row may start on the following cycle.

Each logical state is 130 FP32 words, or 520 bytes. The wrapper stores both states internally, **1,040 bytes per active head**, an extra 520 bytes over the original recurrence. This excludes temporary arithmetic registers and control. The original stand-alone PE expects its 520 bytes from the caller. A fair hardware comparison must account for that storage too. The local vector needs one LANES-wide read and write per cycle at peak. The running vector needs one 32-bit read and write per cycle at peak. These are asynchronous-read arrays with synchronous writes in RTL. Physical mapping and RAM port availability affect their cost.

## Cycle measurements

For N positive keys and G = ceil(N / BLOCK), the no-stall cycle count from the first accepted start through the last accepted output is

```text
N * I + 131 + 139 * (G - 1) + 128
I = 115 for C4, 71 for C8
```

The first block spends 129 word issues plus two drain cycles on the copy. Each subsequent block adds eight cycles for comparison, subtraction, exponential and capture. The final 128 cycles serialize the vector. No divide is included. At 32 keys per full block, the steady extra cost is 4.34375 cycles per key, or 3.78% above C4 and 6.12% above C8 at equal clock frequency, excluding the final drain. Throughput approaches one key per 119.34375 cycles for C4 and 75.34375 for C8. These are single-row cycle counts. The experiment includes no external-memory model, concurrent heads or post-layout clock estimate.

The 4,096-key case measured 488,952 cycles at C4 and 308,728 at C8, including 17,784 merge cycles. The 8,192-key case measured 977,784 and 617,336 cycles, including 35,576 merge cycles. The matched [serial wrapper](rtl/block_serial_pe.v) has the same pins and output drain but keeps only the local state. It takes `N * I + 128` cycles. [Eight paired RTL runs](../results/blockwise/paired_cycles.csv) at both widths and lengths 1, 32, 33 and 65 confirmed the two formulas. This also shows a short-row cost of 131 extra cycles even if only one block is needed.

## Standard-cell cost with matched state storage

[map_block.py](rtl/map_block.py) runs the same Yosys and ABC mapping and [Liberty path analysis](rtl/timing.md) on the two wrappers. Both include the same PE, local state and scalar output interface. The blockwise top also contains the global state and merge hardware. All arrays map to flip-flops and logic, so an SRAM-based design would require a separate measurement. The table uses [post-buffer estimates](../results/blockwise/asic/estimates.csv) at the Nangate typical corner, 1.10 V and 25 °C, with 30 ps input and clock slew and 5 fF output load.

| Design | Cells | DFFs | Added buffers | Cell area (µm²) | Estimated register path (ns) |
|---|---:|---:|---:|---:|---:|
| Serial C4 | 49,687 | 5,350 | 9 | 76,737.276 | 4.114 |
| Block C4 | 80,672 | 10,052 | 7 | 130,029.578 | 4.296 |
| Serial C8 | 73,601 | 5,936 | 15 | 106,959.664 | 4.307 |
| Block C8 | 104,653 | 10,638 | 14 | 160,170.570 | 4.251 |

The extra state and merge logic cost **69.45% more cell area at C4 and 49.75% at C8**. Both gain 4,702 DFFs, of which 4,160 bits constitute the second logical state. The register path estimate increases by 4.43% at C4 and decreases by 1.31% at C8. Combining those estimates with the measured cycle formulas gives an 8.37% and 4.73% modeled increase in time per key respectively on long rows.

All four buffered estimates reported zero over-capacitance violations, clipped table lookups and unsupported cells. Interconnect, placement, clock skew, routing and process variation are absent. The small C8 timing difference could disappear after physical implementation.

To reproduce the mapping, supply the existing typical Liberty file at `results/pe/cells.lib` with SHA256 `8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1`. Run `python -B experimental/rtl/map_block.py --wasi-root ../mqa-systolic-review` from the repository root for the local WASI toolchain, or omit the option for Yosys on PATH. The 8-lane mapping uses [fixed-parameter tops](rtl/block_asic8.v). Mapping and estimation run sequentially under `results/blockwise/asic`.

## Simulation replay

Run from the repository root with Icarus and NumPy installed.

```powershell
python -B experimental/rtl/block_sim.py
python -B experimental/rtl/block_audit.py
python -B experimental/rtl/block_custom.py
```

For standalone Windows Icarus, append `--windows-library ..\mqa-systolic-review\iverilog\Library` to the first and third commands. The simulator defaults to two workers. For a fast check use `--edges-only` on the simulator and `--available` on the audit. The latter includes any previously simulated fixtures with matching hashes and writes the same CSVs as the full audit.

For custom inputs import [block_custom.py](rtl/block_custom.py) and call `replay(q, k, v, lanes=4, lib=None, serial=False)` with a vector of length 128 and two nonempty arrays of shape (N, 128). Set `serial=True` for the matched baseline. Inputs are rounded to binary16. The function checks RTL against FP32 and returns the raw and normalized outputs, cycle count and any block states.

The [testbench](rtl/tb_block_attention_pe.sv) captures the merged state after each block through simulation-only taps and independently captures the final output stream. [block_audit.py](rtl/block_audit.py) compares both with a separate FP32 implementation, checks the previously proposed software grouping, and validates no-stall cycle counts. It compares normalized outputs at real block boundaries with a stable FP64 dense reference using exactly the same binary16 inputs. Intermediate keys within a block have no global output. The tolerance for a component is `5e-6 + 1e-5 * abs(reference)`. Designed accuracy failures are recorded. A raw RTL mismatch fails the audit.

Generated [summary](../results/blockwise/summary.csv), [boundaries](../results/blockwise/boundaries.csv) and compressed raw words are under `results/blockwise`. This directory is ignored by Git.
