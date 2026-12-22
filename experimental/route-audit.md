# Auditing routed attention power

> Historical experiment, **not the target architecture**. See the [design report](../report/report.tex) for the shared-head KV-stationary array.

## What the first eight follow-up layouts establish

The [shared-scalar batch](../results/cluster/native_49946288280.csv) and [gated batch](../results/cluster/native_49948576509.csv) completed routing and extraction. All eight report zero router violations and positive setup and hold slack at 6 ns. The [collector](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49954306774) preserved the results. The original gated eight-token layouts include the following figures.

| Tile | Routed design area µm² | Setup ns | Hold ns | Leakage mW | Vectorless total mW |
|---|---:|---:|---:|---:|---:|
| Striped with shared scalar | 289,589 | 1.2926 | 0.1103 | 8.253 | 14.001 |
| Two-column rolling | 176,417 | 1.2071 | 0.0853 | 5.095 | 13.282 |
| Plain cached | 175,954 | 1.2192 | 0.0957 | 5.074 | 103.825 |

The 10% primary-input switching assumption produces very different totals on closely related cached designs. It cannot establish operation under a 15 mW workload cap. Each new paged design needs its own extraction, pin activity and power report.

## Why annotation needs a control experiment

OpenROAD v2.0-17598-ga008522d8 embeds a version of OpenSTA whose [VCD reader](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/ReadVcdActivities.cc#L178-L199) searches for **pins**. RTL stimulus traces alone cannot identify the additional buffers and clock nets created by implementation. The [annotation script](asic/page_annotate.tcl) loads the routed Verilog and SPEF in a fresh process and applies the activity of each connected pin with [OpenSTA's pin setter](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.i#L98-L105). A gated clock that passes a fraction p of the rising edges has 2p transitions per cycle and 0.5p duty for a 50% source clock. Global activity would [disable propagation](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.cc#L615-L635).

Even successful pin lookups can overstate coverage. OpenSTA's [activity traversal skips register clock-to-output arcs](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.cc#L329-L334). Its [visitor applies user activity](https://github.com/The-OpenROAD-Project/OpenSTA/blob/aa598a2f14c5c142e90391a69988523505e7db3d/power/Power.cc#L383-L394) when it reaches the corresponding vertex. The synthetic SRAM's read bus is driven by a rising clock arc. A direct test assigning a toggle to a read bit left its switching power at zero, even when its pin lookup succeeded.

The optional `ASIC_RAM_BRIDGE=1` sensitivity adds one auxiliary zero-delay CE-to-read-bus timing arc in a temporary SRAM Liberty copy. The original clock arc, all power tables, pin capacitances, layout and SPEF remain unchanged. This makes the read bus reachable by the activity visitor. It also creates a synthetic timing path. Use **only the unmodified view for timing**. Use both views to assess power sensitivity. Changes in propagated slew and activity coverage can affect downstream logic. Neither view captures all glitches or substitutes for silicon measurements.

## Reproduce the annotation test

From the repository root with the pinned OpenROAD executable on PATH, run the following.

```sh
python3 -B experimental/asic/platform_files.py
python3 -B experimental/asic/page_power_smoke.py
```

The [test](asic/page_power_smoke.py) uses one bank, a clock gate, a clock buffer, eight registers and a synthetic one-net SPEF. The six cases passed on the pinned binary using an isolated local Linux guest. Each case assigned all 17 selected pins.

| Synthetic stimulus | Original | Auxiliary view |
|---|---:|---:|
| SRAM internal power, stopped clock | 33.721 µW | 33.721 µW |
| SRAM internal power, full clock | 533.271 µW | 533.271 µW |
| SRAM output switching, one bit toggling once per cycle | 0 µW | 0.619146 µW |

A separate reimport of the [existing routed probe](../results/asic/probe-power.log) reproduced 0.646447 mW under the original 10% activity assumption. The auxiliary arc changed its setup slack from 5.032363 ns to 4.610149 ns. Its hold slack remained −0.049534 ns. This small circuit tests the flow and is excluded from the attention benchmark.

For each real workload compare the assigned pin count with the replay ledger, inspect all misses and check the macro and clock breakdowns. Treat a zero macro switching result with active read data as suspect. A throughput claim needs a valid numerical digest, matched KV and query traffic, timing closure and a power budget that accounts for both leakage and dynamic switching.
