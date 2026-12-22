# When the alternating wave pays for its relays

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**The case for alternating the wave is strongest when latency matters and there is spare power.** On the 28,185-request Azure length mix, a 200 MHz W8 wave projects 3.6356 ms per cold attention layer versus 3.7062 ms for dual broadcast. This saves 1.905% of elapsed time, or 1.942% more requests per second. At a common 90 W average cap, the projected advantage shrinks to **0.157%**. Suppressing half of the idle PE register clocks on both machines reverses the ranking. There is no reliable energy advantage at that margin.

All large-array numbers below are projections from event counts and typical-corner cell models. No large-array layout, measured chip power, peak-current limit or working 200 MHz physical design is implied.

## Matched comparison

Use one fixed machine per trace. All machines process the same 32 query heads, dimension 128, and 1,936,181,500,992 useful head-key updates over 40,421,844 tokens. The [pipeline counts](../results/cluster/pipeline_lengths.csv) and [fused counts](../results/cluster/trace_fused_lengths.csv) include cold fills, query turnover and drains. Off-chip bytes agree at 682,967,476,224 per trace. The stage here is one causal prefill attention layer through raw state extraction. Exclude output division, host work, projections, model weights, inter-layer effects and DRAM/PHY energy.

The following table uses 1.1 V and a 5 ns clock. The mapped 580 mm² core allowance includes a 5.8 mm² steering reserve, four source registers and SRAM clock gates. Add the **same 76.775 mm²** for 8 MiB of shared KV storage and eight rows each of Q and raw O buffering, estimated in small 32×64 macros with gates. This caps total modeled cells at 656.775 mm². Placement overhead and whitespace are additional.

| Design | Columns | Core mm² | Mean ms | Mean W | Mean mJ | Relay dynamic mJ |
|---|---:|---:|---:|---:|---:|---:|
| W4 dual broadcast | 356 | 579.755 | 3.7857 | 104.47 | 395.48 | 0 |
| W4 K4 paired | 354 | 579.030 | 3.7710 | 104.75 | 395.00 | 0.704 |
| W4 alternating wave | 354 | 578.948 | 3.6902 | 106.29 | 392.25 | 1.444 |
| W4 alternating with swap | 354 | 579.033 | 3.6902 | 106.24 | 392.04 | 1.228 |
| W8 dual broadcast | 217 | 579.592 | 3.7062 | 105.64 | 391.52 | 0 |
| W8 K4 paired | 216 | 579.957 | 3.7285 | 105.37 | 392.86 | 0.719 |
| W8 alternating wave | 216 | 579.857 | 3.6356 | 107.22 | 389.82 | 1.493 |
| W8 alternating with swap | 216 | 579.960 | 3.6356 | 107.17 | 389.61 | 1.275 |

The K4 schedule keeps a serialized boundary between pairs. The [alternating schedule](../analysis/pipeline_cluster.py) instead reuses an edge in either direction. Each edge passes complete KV tokens. One extra staging relay per source handles parity, charged separately from payload movement. In the W8 trace, there are 59.330 billion payload reads and as many writes plus 151.6 million parity reads and writes. Pairing adjacent edge stores and swapping their logical ownership every slot keeps all reads while dropping total writes from 59.482 to 29.969 billion. The extra selector and continuing clock costs leave a saving of just 0.218 mJ in dynamic energy per request. This is a modeled optimization.

**Independent small check.** For four W4 columns and 16 tokens the wave model reproduces 34 compute slots, 2,752 central reads, and 5,568 reads plus 5,568 writes on local links, in 64-bit units. The [one-head compact RTL](../results/cluster/compact.csv) and [dual RTL](../results/cluster/dual16.csv) produced identical 2,080-word outputs on each of two SantaCoder inputs in 4,170 and 4,301 stall-free cycles respectively. The small RTL uses independent sources. The scaled model adds parity staging and a different DMA service model, so only the matching event classes are checked.

## Where the gain disappears

For each pooled trace, let D be dynamic mJ per request, L leakage W, P the shared average W limit and T the nominal ms. Charge elapsed ms as max(T, D / (P − L)). This throttles frequency at fixed voltage and scales the whole service timeline in clocks. It assumes back-to-back operation and one average limit over the trace. Absolute power is especially sensitive to process, SRAM size, wire loads and application activity.

| Average cap | W4 wave vs W4 dual | W4 wave vs fastest dual | W8 wave vs fastest dual | W8 swap vs fastest dual |
|---|---:|---:|---:|---:|
| 90 W | +0.500% | −0.343% | +0.157% | +0.220% |
| 120 W | +2.587% | +0.433% | +1.942% | +1.942% |

Positive values indicate greater throughput. The fastest dual in this table is W8. Applying a multiplier to **all** relay dynamic energy while leaving relay leakage, schedule and area intact gives the following equality points. Values below 1 mean the wave already loses at the calibration point.

| Average cap | W4 wave vs W4 dual | W4 wave vs fastest dual | W8 wave vs fastest dual | W8 swap vs fastest dual |
|---|---:|---:|---:|---:|
| 90 W | 2.147× | 0.214× | 1.348× | 1.571× |
| 120 W | 42.867× | 37.171× | 37.011× | 43.328× |

The high 120 W thresholds reflect idle power headroom and a small relay fraction. They hold only while the clock remains achievable. A W8 wave period over 5.097 ns would lose the fixed-clock advantage over a 5 ns W8 dual. At 90 W only 0.520 mJ of extra dynamic cost per request erases the W8 wave lead. Doubling relay energy gives −0.293%. The separate code and conversation mixes give +0.073% and +0.278% at baseline. Halving idle register clock energy symmetrically gives −0.168% pooled, or −0.105% with swapping.

The available [small pre-CTS placement results](../results/asic/placement_costs.csv) show 21.9–27.0% cell area growth after resizing and buffering. The cached example's input-propagated 10% power rises from 0.21918 W [without wires](../results/asic/equal_power.csv) to 0.34639 W after placement. As a deliberately coarse stress case, scaling nonclock PE logic and relay logic by that 1.5804 ratio moves W8 wave to −0.230% at 90 W and −0.288% at 120 W against the newly strongest W4 dual. Propagated vectorless power is a different experiment from replay. The ratio only sets a sensitivity point. No placed timing, power or area improvement transfers automatically.

## A more valuable target for power

The [pipelined exponential](rtl/fp32_exp_pipe.v) advances every cycle even though the [PE](rtl/attention_pe.v) uses a single result per key. The optional netlist audit counts **330 registered exponential bits** out of 1,377 DFFs at W4 and 2,091 at W8. The proposed change enables this pipeline only for the six clocks of EXP_WAIT. Delta is registered on the preceding DIFF edge. Five enabled edges shift the desired input through the pipe and the sixth consumes the result. Unused pipeline data would be flushed on the next key. This keeps the arithmetic schedule intact and avoids serializing simultaneous head results.

Charge one CLKGATE_X1 per four lockstep heads and twelve CLKBUF_X3 branches, 110 DFF pins per branch. Nominal pin loads of 17.05 fF and 104.46 fF are below the respective 60.73 and 181.89 fF library limits. Charge the gate input every clock, one enable pair per key group, six output pulses with a 25 fF load, maximum tabulated buffer internal energies per edge and 8.2035 fJ per suppressed stationary DFF pulse. Retain all signal energy. Each group adds 19.418 µm² and 0.415 µW leakage. Decode and clock-tree layout beyond these cells are unpriced. Sharing the gate requires lockstep enable across four heads. The enable timing, clock balancing, reset entry and stalls require RTL and physical checks before claiming these savings.

| At 200 MHz | Without exp gating, mJ | With exp gating, mJ | Projected saving |
|---|---:|---:|---:|
| W4 dual | 395.48 | 373.29 | 5.61% |
| W4 wave | 392.25 | 370.78 | 5.47% |
| W8 dual | 391.52 | 378.74 | 3.26% |
| W8 wave | 389.82 | 377.37 | 3.19% |

Without this change W8 wins within each family throughout 60–150 W. Applying it symmetrically moves the pooled W4-to-W8 [crossovers](../results/cluster/frontier_crossovers.csv) to **100.39 W for dual, 102.50 W for wave, and 102.45 W for swap**. Below those points W4 is faster. At 90 W W4 wave beats W4 dual by 0.304%, or 0.371% with swap. A useful next test is to gate the exponential on both RTLs, compare bitwise under stalls, and time the clock-enable and hold paths before scaling out.

## Accounting and limitations

* The [calibration](../results/cluster/frontier_calibration.csv) uses both eight-token SantaCoder replays of the [W4 rolling array](../results/asic/rolling_activity.csv). Take logic internal, net charging and flop data energy per 36 useful head-keys and register clocks per four PE cycles. W4 costs 2,791 pJ per useful head-key and 11.67 pJ per physical PE clock. Scale to W8 by the ratio of 24-key 30 ps nonclock arithmetic energy in the [W4](../results/power/internal/c4.csv) and [W8](../results/power/internal/c8.csv) cell replays and the mapped register-count ratio. Leakage scales by mapped logic area after subtracting RAM leakage. The rolling proxy bundles some steering into each PE. Masked data activity, glitches, global broadcast distribution and control fanout remain uncertain.
* Each head-key charges 32 Q reads and 64 U writes. First-key U reads are skipped and replaced by extraction, giving 64 U reads per key on average, plus 32 Q writes per row. Charge reads and writes for shared KV, Q/O and staged Q, 64 bank operations per 512-byte relay direction, and all parity movements. A gated access costs 3.654 pJ including 3.02755 pJ synthetic RAM clock, replay-derived RAM data and gate overhead. A shared two-bank gate costs 3.646 pJ per accessed bank after removing duplicate load charging. Every gate input remains clocked. Common source register clocks and logic-area leakage are included. The four source register data paths and long-distance wire energy are absorbed only indirectly in proxies.
* The [paired](../results/asic/paired_activity.csv) and [direct](../results/asic/direct_activity.csv) replays match outputs, 1,667 clocks and 5,376 reads. Paired adds 21 complete relay writes. The modeled incremental logic charge assigns their entire nonclock signal difference to links, 120.73 pJ per token, plus 0.605 pJ and 52.1 µW per W4 link per clock and in leakage respectively. W8 doubles these last two terms. Addressing and source switching also differ. Charge two direction selectors, or three with swapping, at 50% toggles per read token and 6.24 fJ per MUX event including a hypothetical 5 fF load. The swap case retains full read-side logic cost.
* The [area table](../results/cluster/frontier_area.csv) includes state clock sharing for identical bank enables. W4 pairs the two U banks, W8 pairs 0/1 and 2/3. Each pair presents 50 fF before wires. Individual gates on all banks leave 95,538 µm² for W8 wave but overshoot the cap by 7,423 µm² for W8 swap. With grouped gates and exp gating W8 swap has only 6,826 µm² spare. No claim of physical fit follows from this. A separate spare-row K idea also faces a port collision with high-half U extraction during W8 turnover. Even optimistically eliminating two 32×64 macros on every W8 edge frees under 1 mm² against 2.643 mm² for one additional 32-head column.

## Reproduction

From the repository root run `python -B analysis/power_frontier.py --replay` to regenerate the [area](../results/cluster/frontier_area.csv), [breakdown](../results/cluster/frontier_energy.csv), [power sweep](../results/cluster/frontier_sweep.csv) and crossover tables from [aggregated inputs](../results/cluster/frontier_inputs.csv). The [script](../analysis/power_frontier.py) has a separate default mode that rebuilds the inputs from full CSVs, checks per-length counters and hashes, and checks each array against its area cap. Add `--audit-maps` when local `results/asic/unit/u4.json` and `u8.json` are available. The full and replay modes gave identical sweep SHA-256 values for 168 component estimates and 5,376 power scenarios. Select `trace=pooled, idle=1, wire=1, exp_gate=0, relay_mult=1` for the main comparison.
