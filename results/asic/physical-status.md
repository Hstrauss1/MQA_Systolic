# Local emulator snapshot

For the corrected Linux runs see [native results](../../experimental/native-results.md). This earlier local experiment used the original alias handling.

Snapshot at 2026-12-16T17:58:47+00:00.
This table records completed stages. A log can remain after a process stops. The linked and cached jobs use identical 840 µm square cores and a 6 ns target. The additional banked run omits early power reporting.

| Design | Last complete | Route flag | DRC count | Latest timing | Setup ns | Hold ns | Observation |
|---|---|---:|---:|---|---:|---:|---|
| [linked](linked-power.log) | place |  |  | placed_ideal_clock | 1.1558 | 0.0326 | see log |
| [cached](cached-power.log) | place |  |  | cts_before_repair | 1.1907 | -0.3518 | see log |
| [banked](banked-power-direct.log) | place |  |  | cts_before_repair | 1.2081 | -0.3064 | see log |

## Matched power estimates

OpenSTA propagates 10% input activity. Values differ from workload replay. The budget is the lower total power at each shared stage. The projections scale dynamic power with frequency at fixed voltage. A frequency change cannot fix failed hold checks.

- **unplaced_no_wire** at 219.178 mW gives 108.40 MHz linked and 166.67 MHz cached. Both reported hold slacks are nonnegative.
- **placed_ideal_clock** at 346.395 mW gives 107.81 MHz linked and 166.67 MHz cached. Both reported hold slacks are nonnegative.

**No matched routed result with clean setup and hold is established.**

[All timing reports](flow_timing.csv) · [Shared power reports](equal_power.csv) · [Workload activity estimates](activity_summary.csv)
