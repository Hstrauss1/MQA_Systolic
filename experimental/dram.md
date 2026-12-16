# Carry traffic on a synthetic memory channel

This experiment tests sensitivity to access order, request size and locality when prefill spills partial attention state. The model uses a single aggregate link and a single open row. All timing parameters are illustrative. They have no calibration to a specific memory technology.

## Scheduling rules

[CarryDram](../analysis/carry_dram.py) accepts one contiguous byte range per call. Addresses for Q, K, V, outputs and spills must be assigned explicitly by the scheduling experiment. They share one address space and should occupy disjoint ranges unless reuse is intentional.

1. The call order fixes the service order. The bus starts each request at the later of its earliest issue cycle and the prior bus release. A future reservation can therefore block a later call even if that call is ready earlier.
2. The channel rounds the beginning down and the end up to burst boundaries. Repeated access to the same burst pays for the burst each time. There is no caching or coalescing across requests. A zero-byte request returns its earliest issue cycle with no model changes.
3. Each direction change costs a turnaround. The first row is cold. Each change of row incurs one open penalty, including every row crossed within a request. The last row remains open during idle periods. Each contiguous portion of a row costs its physical payload divided by bandwidth, rounded up separately to whole cycles.
4. Service ends after the data beats and penalties. The caller sees completion after an additional fixed latency, while the next independent request may start as soon as the bus is free. Both reads and writes have this response tail. A request depending on another must use the predecessor's completion as a lower bound on its earliest issue time.

For example, a 512-byte cold read at cycle zero with the defaults and 512 B/cycle bandwidth costs 24 cycles to open a row and one data cycle. It completes at cycle 65. A second independent aligned read in the same row can start at cycle 25 and finish at cycle 66. A dependent read must wait until at least cycle 65 to start.

## Interpreting results

| Default parameter | Value |
|---|---:|
| Burst | 64 bytes |
| Row | 8,192 bytes |
| Cold or changed row | 24 cycles |
| Direction change | 8 cycles |
| Pipelined response latency | 40 cycles |

Bandwidth is a peak data rate. For long contiguous full-row transfers on the synthetic 512 B/cycle channel, the effective rate approaches **204.8 B/cycle** because each 8 KiB row takes 16 data cycles plus 24 open cycles. This intentionally exposes the cost of serialized row changes. It omits bank parallelism, controller scheduling, refresh, finite queue limits, and contention outside the modeled stream.

The counters satisfy these identities for all nonempty runs.

    busy_cycles = data_cycles + open_cycles × row_misses + turn_cycles × turns
    last_completion = bus_free + latency
    data_cycles × bandwidth ≥ read_bytes + write_bytes

Use the same traffic granularity and address mapping across competing schedules. Report useful and physical bytes separately. Sweep open and turnaround penalties down to zero alongside alternative page sizes. Even with all penalties zero, request and row boundaries can waste fractional beats. If the conclusion depends on these choices, validate the trace on a bank-aware memory model before making a hardware claim.

## Verification

From the repository root, run the standard-library tests.

    python -B analysis/check_carry_dram.py

The [checks](../analysis/check_carry_dram.py) cover overlapping responses, true dependencies, direction changes, idle gaps, misaligned bursts, exact row boundaries, very large transfers and 10,000 deterministic requests compared with an explicit burst-by-burst reference.
