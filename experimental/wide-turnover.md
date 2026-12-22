# One-head W8 query turnover

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The [adapter](rtl/wide_turnover.v) wraps an unchanged [W8 fused PE](rtl/cluster_fused_pe.v). Icarus passed **40 complete jobs and six reset interruptions** with the single-port SRAM collision assertions enabled. All 18,850 raw FP32 words across 145 outputs matched the W8 software order bit for bit. The largest absolute error after dividing U by the denominator was 1.9342 × 10⁻⁷ against stable FP64 attention. See the [case results](../results/cluster/wide_turnover.csv).

## Timing and interface

Supply each Q as sixteen 128-bit beats accepted on q_valid and q_ready. A command transfers on key_valid and key_ready. Assert key_last for the last key of each query. The first command after reset or a last key begins a fresh softmax. The source must supply each 128-bit K and V beat when take_k or take_v is asserted. This interface assumes locally available K/V.

| Relative clock | Stall-free action |
|---|---|
| 0 | Launch. Read Q0 from banks 0/1. If the previous query just completed, transfer its max and denominator header and request its first high U half from banks 2/3. |
| 1–16 | Accept 16 K beats. Emit U words 1, 3, …, 31. |
| 17–32 | Emit U words 0, 2, …, 30. The first low-half read was issued at 16 after the last Q read. |
| 17 | On a continuing query only, prefetch prior U0. |
| 18–33 | On the last key of a continuing query, install the next Q in the upper half of banks 0/1. |
| 36, 38, …, 66 | Accept V. The corresponding U writes follow three clocks later. |
| 70, 71 | Commit the key, then launch the next key. |

These output and replacement operations belong to different phases of an ordinary multi-key row. A one-key middle row has both obligations. It skips prior-U reads, waits for the old output to drain, then installs Q in slots without U writes. Its Q input can be discontinuous even when the key interval stays at 71. The testbench checks the three-clock V-to-write relationship on every cycle. A change in the arithmetic pipeline would require rechecking this dependency.

The output packet begins with out_meta and includes 32 U beats labeled by out_word. The receiving scoreboard places each beat into its canonical four-element slice. An integrated system needs a sink that accepts those labels or a reorder buffer. No such buffer is charged to this PE. A stalled U beat repeats its SRAM read so it remains valid under the test memory's inactive-to-X contract. The first new V handshake waits for old output retirement. A key arriving after the start of a drain waits until the drain ends, and incomplete Q loads may resume in idle. The controller blocks replacement on the first noninitial V beat too. A randomized Q stall originally exposed a conflict there with the next prior-U read.

## Results and scope

Eight full-rate jobs issued 67 keys with 21 row transitions. Every launch interval was exactly 71 clocks, with all 336 replacement Q beats accepted while the PE was running. Total elapsed clocks in each full-rate job equal 16 for initial Q plus 71 per key plus 33 for final drain. The last four SantaCoder positions on head zero in prefix-length order 4, 1, 3, 2 took 759 clocks on each of the two sources. These are four-token causal windows and omit earlier context.

| Mode | Complete jobs | Output stall clocks | UV hold clocks | Replacement beats overlapped |
|---|---:|---:|---:|---:|
| Full rate | 8 | 0 | 0 | 336 |
| Random output stalls | 8 | 629 | 373 | 336 |
| Q and output stalls | 8 | 624 | 161 | 304 |
| Prolonged output holds | 8 | 1,438 | 1,079 | 336 |
| Late commands | 8 | 574 | 0 | 336 |

The [testbench](rtl/tb_wide_turnover.sv) checks all handshakes, output stability, ordered labels and timing. The [checker](rtl/check_wide_turnover.py) compares reordered raw words to the independent software model and the normalized output to FP64. Synthetic cases cover ties, a late maximum, random values and consecutive single-key rows. A local one-head result does not validate multi-column arbitration, K/V fetch scheduling, simultaneous sinks, timing closure or the energy estimates.

Run `python -B experimental/rtl/check_wide_turnover.py --real` from the repository root with NumPy, Icarus and the two local activation archives. Add `--windows-library ..\mqa-systolic-review\iverilog\Library` for the portable Windows distribution. Omit `--real` for 30 synthetic jobs and six resets. The command writes the case CSV for the selected workloads.
