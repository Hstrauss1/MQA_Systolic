# Direct token-bank reads for the paired schedule

[cached_direct.v](rtl/cached_direct.v) implements the same eight-token command and tagged outputs as [cached_pair.v](rtl/cached_pair.v), with four query positions, four lanes, one head and four FP16 key/value pairs per input beat. Its fixed parameter list is `W=4, H=1, C=4, N=8, F=4`. The original source header mentions `RELAY_SRAM` in error. The module declaration omits that parameter, so remove any such override when instantiating it. The measured source was preserved for mapping reproducibility, SHA-256 `e5438a67e1b8ff3f6c35c1cd53f5310ceea52a337fad5bd3cca4029a9cb4cbe7`.

## Data movement

At four lanes a token's 128 FP16 elements occupy exactly one 32×64 macro. The eight tokens use eight key and eight value macros. A prefix read of token t fans out to all remaining prefix columns. During the wave, column j gets token `t−2−j` directly. All wave tokens are distinct and smaller than t. The original columns' launch, first-key, turnover and output behavior are preserved.

| Slot | Active token indices in column order | Distinct reads per K or V beat |
|---:|---|---:|
| 0 | 0, 0, 0, 0 | 1 |
| 1 | –, 1, 1, 1 | 1 |
| 2 | 0, –, 2, 2 | 2 |
| 3 | 1, 0, –, 3 | 3 |
| 4 | 2, 1, 0, – | 3 |
| 5–9 | t−2, t−3, t−4, t−5 | 4 each |

K and V arrive in disjoint phases. Each token shares one 64-bit data bus across both phases. A one-hot selection per column feeds a single 64-bit operand register, enabled on active SRAM returns. One shared address serves all participating banks. The last K consumption requests V beat zero. The next key's first read overlaps the previous completion, preserving the original initiation interval.

## Per-command memory accounting

The direct design has 16 token and 12 local-state macros, for 28 total. The SRAM-relay pair has 34. Both store the same 512 initial 64-bit KV words. The [testbench measurements](../results/cached/direct.csv) count 64-bit operations on the token and relay stores. Local PE state operations are outside this table.

| Operations | SRAM relay pair | Direct |
|---|---:|---:|
| Token reads | 768 | 1,920 |
| Relay reads | 1,152 | 0 |
| Token writes | 512 | 512 |
| Relay writes | 1,344 | 0 |
| Total | 3,776 | 2,432 |

The read count stays at 1,920. The 1,344 eliminated writes are the three relays' 8, 7 and 6 forwarded records of 64 words each, including final writes that are never consumed. This reduces operations on these stores by 35.6%. That percentage cannot be applied to total energy. Wider distribution, steering logic, different capacitive loads and SRAM control activity require a separate mapped estimate. All eight tokens have dedicated banks in this geometry. A longer context with shared token banks needs a new conflict and routing analysis.

## Verification

From the repository root run `python -B experimental/rtl/check_direct.py`. For the separate Windows Icarus bundle append `--windows-library ../mqa-systolic-review/iverilog/Library`.

The [checker](rtl/check_direct.py) simulates both implementations together with the same requests, reset, and backpressure. It checks ready and valid at every active clock, query tags, internal clock-by-clock slot and launch alignment, all consumed K and V operands, and every valid output bit including held packets. It reconstructs the state by row index and compares against the ordered FP32 implementation and dense FP64 attention. The bench includes random data, ties, a late maximum, prolonged stalls and resets during fill, compute and output.

Five full commands and three reset-abort cases passed. All 5,200 FP32 state words matched bit for bit. The largest normalized error against FP64 was 1.58×10⁻⁷. With random data and the two stall patterns, both designs took 1,883 and 2,011 clocks, respectively.

Unstalled timing is 256 KV fill clocks, 128 initial Q clocks, one prime, ten 115-clock slots, and 132 final output clocks. The total is 1,667 clocks after command acceptance. The paired turnover windows carry the remaining four Q loads and first four output rows.

For synthesis use `sram_blackbox.v`, `fp32_math.v`, `fp32_exp.v`, `fp32_exp_pipe.v`, `attention_pe.v`, `cached_pe.v` and `cached_direct.v`. The functional checker also compiles the original paired design and uses `sram_model.sv` for the synchronous 1RW contract.
