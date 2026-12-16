# Streaming prefill schedule selector

[adaptive_select.v](adaptive_select.v) chooses the lowest unsigned cost from host-supplied candidate estimates. The host computes the estimates and determines which schedules are feasible. This RTL only compares candidates. It contains no attention engine, cost predictor or memory scheduler.

## Interface

Send one or more candidates per workload. Each accepted beat transfers an ID, a 64-bit estimated cycle count and an `in_last` marker. Assert the marker only on the final candidate. With no stalls, three candidates occupy three rising edges. The registered result is valid immediately after the last accepted edge. The selector can retire that result and accept the next workload's first beat on the same edge.

| ID | Candidate | CSV column |
|---|---|---|
| 0 | Spill | `spill_est` |
| 1 | Grouped | `group_est` |
| 2 | Hybrid | `hybrid_est` |

* The host reserves ID 3. The RTL assumes legal IDs. Equal costs favor the smaller ID regardless of arrival order.
* Reserve `18446744073709551615` for an unavailable schedule. If all costs equal this sentinel, the selector still emits a completion with `result_available=0`. The ID is the smallest submitted ID. Do not launch a schedule on that completion.
* Transfers require both valid and ready high. Hold a stalled candidate stable. The selector holds a pending result stable and blocks incoming candidates while `result_ready=0`. Sample result fields only when `result_valid=1`.
* Active-high synchronous reset aborts partial and pending workloads. Both handshake interfaces are disabled during reset.

## Simulation

From the repository root, run the self-contained tests with Icarus on PATH. The second command also checks generated decisions.

```powershell
python -B experimental/rtl/check_selector.py
python -B experimental/rtl/check_selector.py --replay results/adaptive/decisions.csv
```

For the standalone Windows Icarus 13 stages, append `--windows-library <path-to-Library>` to either command. [check_selector.py](check_selector.py) uses the existing [compiler helpers](check_icarus.py). The CSV must include the three decimal cost columns and a decimal `selected_id`, in any order. Extra fields are ignored. Values outside the unsigned 64-bit range are rejected before simulation.

[tb_adaptive_select.sv](tb_adaptive_select.sv) checks each choice and its winning cost, permutes arrival order, and inserts input gaps and output backpressure. The standalone run passed 10 directed workloads, 1,024 pseudorandom workloads with seed `0xc0de5107`, and two reset aborts. A three-row replay fixture passed. A deliberately incorrect winner caused a test failure. Replay agreement establishes consistency with the supplied estimates and decision labels. It cannot establish the accuracy of those estimates.

## Generic synthesis

From this directory, the following command reproduces the synthesis passes.

```powershell
yosys -p "read_verilog adaptive_select.v; synth -top adaptive_select -noabc; check -assert; stat"
```

Yosys 0.71 reported **539 generic cells**, including 68 enabled flip-flops with synchronous reset, 200 AND, 72 NOT, 133 OR and 66 XOR cells. Structural checks reported zero problems. The count excludes host logic and downstream execution. No technology mapping, area, timing closure, energy or routing measurements are implied.
