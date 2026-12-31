# Extracted timing and power for the two scaled engines

Each job covers one four-token causal prefill with two heads. The output divider is external. Both use a 1,440 µm square core, the same 0.43 placement density target, 12 ns clock, metal 2–10 routing limits, timing repair, SRAM views and extraction settings. The common core allocation is 2.0736 mm². The design areas below are the occupied areas reported by OpenROAD. No padding or fractional replication equalizes cell area.

| Engine | Area (µm²) | Setup slack (ns) | Hold slack (ns) | Routing violations | Clocks |
|---|---:|---:|---:|---:|---:|
| [Array](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/52083979801) | 379,437 | 5.5574 | 0.0634 | 0 | 862 |
| [Tiled](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/52083979892) | 364,431 | 7.2394 | 0.0739 | 0 | 459 |

At the same clock, the array delivers **0.5325×** the tiled throughput and uses **4.12%** more reported area.

## Power and latency at a 15 mW engine limit

The design clock is 83.33 MHz. Energy and latency refer to the full job. The capped estimate holds voltage, activity per clock and leakage constant and scales only dynamic power with frequency. The cap excludes external memory and the rest of the system. A dash means the timing or leakage constraints leave no feasible estimate.

| Activity | Engine | Design mW | Design nJ | Leakage mW | Capped leakage | Capped MHz | Capped µs | Capped nJ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Settled pin replay | Array | 30.602 | 316.55 | 10.703 | 71.4% | 17.99 | 47.90 | 718.56 |
| Settled pin replay | Tiled | 35.853 | 197.48 | 10.250 | 68.3% | 15.46 | 29.69 | 445.32 |
| SRAM sensitivity | Array | 30.812 | 318.72 | 10.723 | 71.5% | 17.74 | 48.59 | 728.78 |
| SRAM sensitivity | Tiled | 36.095 | 198.81 | 10.258 | 68.4% | 15.29 | 30.01 | 450.18 |
| Primary inputs only | Array | 43.498 | 449.94 | 10.682 | 71.2% | 10.97 | 78.61 | 1179.14 |
| Primary inputs only | Tiled | 22.371 | 123.22 | 10.280 | 68.5% | 32.53 | 14.11 | 211.64 |
| 5% assumed | Array | 361.148 | 3735.71 | 10.660 | 71.1% | 1.03 | 835.36 | 12530.44 |
| 5% assumed | Tiled | 22.072 | 121.57 | 10.247 | 68.3% | 33.50 | 13.70 | 205.54 |
| 10% assumed | Array | 361.210 | 3736.36 | 10.660 | 71.1% | 1.03 | 835.59 | 12533.85 |
| 10% assumed | Tiled | 22.673 | 124.88 | 10.247 | 68.3% | 31.88 | 14.40 | 215.98 |
| 20% assumed | Array | 365.093 | 3776.52 | 10.661 | 71.1% | 1.02 | 844.87 | 12673.05 |
| 20% assumed | Tiled | 23.874 | 131.50 | 10.247 | 68.3% | 29.07 | 15.79 | 236.86 |

## Array throughput divided by tiled throughput

Above one favors the array. Equal power uses the lower of the two uncapped powers at the design clock. The last column divides throughput by occupied design area before taking the ratio.

| Activity | At 15 mW | Equal power (mW) | At equal power | Per occupied area at 15 mW |
|---|---:|---:|---:|---:|
| Settled pin replay | 0.6197 | 30.602 | 0.6699 | 0.5952 |
| SRAM sensitivity | 0.6177 | 30.812 | 0.6693 | 0.5933 |
| Primary inputs only | 0.1795 | 22.371 | 0.1897 | 0.1724 |
| 5% assumed | 0.0164 | 22.072 | 0.0173 | 0.0158 |
| 10% assumed | 0.0172 | 22.673 | 0.0182 | 0.0166 |
| 20% assumed | 0.0187 | 23.874 | 0.0199 | 0.0180 |

## What would close the gap?

At 15 mW the array must finish within **534.22 clocks** at its projected clock, or reach **29.04 MHz** at 862 clocks. The corresponding SRAM sensitivity is 532.46 clocks. These are one-variable targets. A new schedule would need a new activity measurement.

If leakage stays fixed, dynamic energy has to fall from 238.79 to 147.99 pJ per clock. With dynamic energy fixed, leakage must fall to 8.067 mW (24.6% lower).

Changing only the common budget cannot produce a crossover under these assumptions. The array has higher leakage, so the frequency ratio increases with budget while both engines are power-limited. Once the array reaches its frequency ceiling, the tiled engine continues to speed up. The highest array-to-tiled throughput ratio is 0.6699 at 30.602 mW.

The assumed input-activity sweeps produce unusually high array power and a very different ranking magnitude. They are diagnostic only. Use settled replay and the SRAM sensitivity for conclusions.

## Coverage and limitations

The settled replay checks the complete state digest for each routed netlist against its own RTL. It models one transition between successive settled samples and clock pulses on the clock tree. The standard memory view can underrepresent output switching. The sensitivity run adds a power-only arc from SRAM enable to data so output activity reaches downstream logic. Timing always uses the unmodified library. Neither view accounts for all glitches or establishes silicon power.

- [Array layout](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/52083979801) with 649,427 annotated pins, 2,432 RAM reads and 768 writes.
- [Tiled layout](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/52083979892) with 635,241 annotated pins, 1,856 RAM reads and 1,280 writes.

[Raw annotation records](physical.json) · [Full precision results](physical.csv) · [Physical workflow](../../.github/workflows/kv-route.yml) · [Rebuild](../../analysis/kv64_physical.py)
