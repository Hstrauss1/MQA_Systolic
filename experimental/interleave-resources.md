# How much does a faster KV-stationary wave cost?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The following maps use the circulating K path. The [striped SRAM experiment](../INTERLEAVED_ATTENTION.md#can-the-same-srams-replace-the-circulating-key-registers) removes the key delay line and checks the change in energy and throughput.

This study separates the lower score mesh from the upper vector units. The array has two KV columns, H concurrent heads and d = 128. Each cell has L independent [serial score MACs](rtl/systolic_scores.v) and one [W-lane value unit](rtl/fast_vpu.v). Each MAC keeps its own query in flight for 128 clocks. There are **2HL** MACs, so doubling the interleave factor doubles the score hardware. The [combiner](rtl/interleaved_scores.v) chooses the one completion per cell for the upper unit. Each query retains the serial dot-product order.

## Complete one-head maps

**Four contexts plus streamed queries reach 1,408 clocks for eight tokens.** At a common clock this gives 2.19× the raw rate of the two-column cached control. It costs 2.16× as much mapped area. After area normalization the rate advantage is just **1.05%**. A 1.05% longer clock period, 15 extra clocks, or 3,166 µm² of extra cells on the wave alone would erase it. Timing and energy require separate evidence.

| N8, H1, W4 | Clocks | SRAMs | Total cells including SRAM, µm² | Rate relative to cached | Rate per area relative to cached |
|---|---:|---:|---:|---:|---:|
| [Cached two columns](../results/asic/activity_summary.csv) | 3,080 | 22 | 139,386 | 1.000× | 1.000× |
| [Paired two columns](../results/asic/rtl_many.csv) | 2,818 | 26 | 155,394 | 1.093× | 0.980× |
| [KV-stationary carry loop](../results/stationary/loop_area.csv) | 3,016 | 26 | 158,011 | 1.021× | 0.901× |
| [L2 wave, all Q loaded first](../results/stationary/resources_wave.csv) | 2,176 | 40 | 269,873 | 1.415× | 0.731× |
| [L4 wave, streaming Q](../results/stationary/resources_qstream.csv) | 1,408 | 40 | 301,740 | 2.188× | 1.010× |

The [integrated comparison](../results/stationary/resources_integrated.csv) uses the entire module and 40 single-port macros for both waves. The four-context map has 210,327.53 µm² of logic and 91,412.80 µm² of memory. QSTREAM starts after the first query's 32 words and installs later queries in their own banks while earlier ones run. The [two RTL traces](../results/asic/score4_reference.csv) confirm 856 compute clocks plus 552 exposed I/O clocks, including 64 turn bubbles in compute. The serial preload projection for this same geometry is 1,632 clocks. The comparison therefore combines extra arithmetic with 224 hidden Q fill clocks. The [cached control](../results/stationary/wave_control.csv) uses a four-way dot reduction. Its arithmetic order differs from the serial mesh, so compare both to the same dense reference rather than demanding identical bits between these two architectures.

Relative to paired and carry, streamed L4 gives 1.031× and 1.122× the rate per area respectively. Continuous area normalization assumes fractional copies and equal frequency. For an illustrative **1 mm² cell budget** with independent ports, three streamed copies fit versus seven cached, six paired or six carry copies. Those integer rate ratios become **0.938×, 1.001× and 1.071×**. Sharing ports or supplying less bandwidth could change the outcome. The wave stores every Q and state locally and uses more banks than the controls. Matching the storage budget and overlapping the control's transfers are important follow-ups.

## Component maps

[Yosys and ABC](../analysis/interleave_resources.py) mapped separate, flattened RTL components to Nangate45 typical standard cells. The [component records](../results/stationary/resources_components.csv) include source, constraint, library and netlist SHA-256 values. Area is the cell sum before placement. No measured clock, chip power or fabrication result is implied.

| Component | Cells | DFFs | µm² |
|---|---:|---:|---:|
| One tagged serial score MAC | 4,624 | 231 | 6,135.822 |
| W4 VPU | 39,481 | 1,346 | 48,821.374 |
| W8 VPU | 62,859 | 1,984 | 76,947.948 |
| W16 VPU | 110,000 | 3,262 | 132,905.038 |

The [component-based area estimate](../results/stationary/resources_points.csv) adds each cell and 2,285.32 µm² per synthetic 32×64 single-port SRAM. It prices the rotating K delay, query and key staging, metadata, alignment, delayed V, six clocks of inter-column U and three clocks of masked bypass at 4.522 µm² per register bit. The one-hot score merge uses a 1.064 µm² two-input gate proxy. This omits much of the address logic, register enables, selectors, routing and timing repair. Flattening can also delete unused boundary signals. The projection is a sensitivity estimate. An integrated map is preferable wherever available.

## Cadence and utilization

The arithmetic initiation interval is S = max(128/L, 128/W) clocks per query visit. The [fixed wave RTL](rtl/wave_array.v) implements L ≤ W. Rows with L > W in the tables assume excess MACs disabled and are excluded from comparisons. Each successive key pair reuses the two columns, re-feeding only unfinished queries. For even N the visit count is (N/2)(N/2+1). Each repeated query must wait at least 128 clocks between launches for its previous serial read to finish. At the turn to a pass with R remaining queries the last-to-first gap is max(S, 128 − (R−1)S).

With all Q preloaded, ready interfaces and no barrier, elapsed clocks are 97N for serialized I/O, plus (visits−1)S, plus excess pass gaps, plus 131 + H−1 + 21 + 128/W for the tail. The [independent check](../analysis/check_interleave_resources.py) reserves context, query and VPU slots, follows tagged K components around the delay ring, and checks U parity and availability across passes. It exercises 96 schedules spanning N = 8, 16 and H = 1, 2, 4, 32. Large head counts are projections. This checker does not substitute for RTL simulation.

| N8, H1, full Q preload | Ideal S | Extra turn clocks | Job clocks | Area proxy, mm² | Rate vs cached | Rate per area vs cached |
|---|---:|---:|---:|---:|---:|---:|
| L1 W4 | 128 | 0 | 3,392 | 0.238 | 0.908× | 0.531× |
| L2 W4 | 64 | 0 | 2,176 | 0.252 | 1.415× | 0.782× |
| L4 W4 | 32 | 64 | 1,632 | 0.280 | 1.887× | 0.938× |
| L8 W8 | 16 | 192 | 1,440 | 0.399 | 2.139× | 0.748× |
| L16 W16 | 8 | 288 | 1,376 | 0.635 | 2.238× | 0.491× |

The 16-way configuration spends 776 of 1,376 clocks moving external data. Only eight distinct queries exist, so its 16 MAC contexts cannot all carry distinct work at once. The [area sweep](../results/stationary/resources_comparison.csv) favors L4 W4 for this short job. At N16 H1 the L8 W8 rate per area leads L4 W4 by only 1.5% in the component model. A small difference in control cost could change that ordering.

## Local memory and bandwidth

The N8 H1 design stores 8 K, 8 V, 8 Q and 16 U macros. N tokens need N(2+3H) macros for these sizes. M and ℓ use another 64NH register bits. The single circulating K path holds 128 FP16 words per column, or 4,096 bits total. Cold K reads cost 32 SRAM words per token, then local taps supply each MAC. Increasing L keeps the ring length fixed and increases the simultaneous tap count. The ring's shift energy remains unmeasured.

For valid L ≤ W, [bandwidth columns](../results/stationary/resources_ports.csv) are in bytes per clock at dense steady state. Average Q traffic is 2LH with a peak of 8LH when each active context reads a 64-bit word every fourth clock. K taps supply 4L across both columns. Shared V reads average 4L and peak at 4W. Each direction of the U path averages 4LH and peaks at 4WH. Each direction of metadata adds 8H/S through registers. Finite passes, inactive lanes, causal masking and the first pass lower actual demand.

| L4 W4 | H1 | H2 | H4 | H32 |
|---|---:|---:|---:|---:|
| Q mean / aligned peak | 8 / 32 | 16 / 64 | 32 / 128 | 256 / 1,024 |
| K taps and V read, each | 16 | 16 | 16 | 16 |
| U read and U write, each | 16 | 32 | 64 | 512 |
| N8 SRAM macros | 40 | 64 | 112 | 784 |

The [V banks](rtl/wave_banks.v) issue W/4 words per column. Each head adds a one-cycle V hop. The [carry banks](rtl/wave_banks.v) use two beat parities with W/2 words per parity per head. Relative to the first upper launch, the U read request starts at +8 and the final write at +21. The 13-clock difference puts concurrent requests on opposite parities because the overlapping launches are evenly spaced in clock parity. No ping-pong duplication is charged. For N8 H1 the array reads 640 Q, 256 K, 1,152 V, 768 restored U and 512 result U words and writes 1,280 U words plus the three 256-word fills. Counts are 64-bit words. External KV, Q and result buses are 16, 8H and 16H bytes per beat respectively, so head scaling assumes wider I/O as well.

## Reproduction

From the repository root, run the two Python commands below. They read the saved component maps, measured baselines and integrated areas. The sweep creates only resources-prefixed CSVs. The second command verifies arithmetic dimensions, scores, bank timing and activity counts at the event level.

```powershell
python -B analysis/interleave_resources.py
python -B analysis/check_interleave_resources.py
```

With the Nangate45 standard-cell Liberty in results/asic/platform/lib, use `python -B analysis/interleave_resources.py --map mac v4 v8 v16` for the components and `python -B analysis/interleave_resources.py --map qstream --retain` for the integrated W4 map and its replay netlist. Append `--portable ../mqa-systolic-review` to either command to use the local Node WASI Yosys toolchain. Each map runs sequentially with private temporary files. Run the two projection and checking commands again after mapping.

The initial two-context measurement predates the optional QSTREAM parameter. Its concatenated source SHA-256 is `56a5bad131b761fe3ee0f3d712c7b8e055b97a96e5564bf43f19d0e907808508`. Running `--map wave` uses the current nonstreaming default, which can map differently. The circulating four-context QSTREAM measurement uses revision `a054992`. Use `--map stripe4 --retain` to map the striped four-context variant at revision `3dbe6f6`.
