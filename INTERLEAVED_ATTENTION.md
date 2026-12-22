# Can a systolic MAC array keep its attention VPUs busy?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**[Follow-up on striped SRAM at 15 mW](STRIPED_ATTENTION.md)** covers the shared scalar pipeline, register gating, completed layouts and a stronger comparison with cached attention over all 28,185 prompt lengths. This page records the earlier implementation.

**Yes, with enough independent queries.** A two-head, two-column array sustained one new query per eight clocks during long passes. On a 32-token SantaCoder window it needed **5,633 clocks** against **34,400** on a four-lane cached engine. That 6.11× ratio compares clock counts with substantially different hardware. In the smaller one-head experiment, changing how the MACs get their keys moved the array from **22.87% more** estimated energy per job than cached W4 to **3.34% less** at the same frequency. Under a shared area and power limit the lead is small and depends on the operating point.

[Original report](report/report.pdf) · [Integrated RTL](experimental/rtl/wave_array.v) · [Checks](experimental/rtl/check_wave_array.py) · [Area](experimental/interleave-resources.md) · [Power](results/stationary/score4_comparison.csv) · [Physical runs](experimental/native-results.md)

## What actually moves

![The original score handoff from each MAC to its upper attention unit](documentation/resources/mqa-designs/FinalOutVector.png)

A column owns one key and its matching value for a pass. Q travels right. K streams down the head rows. Each lower MAC sends one scaled FP32 dot product up to its own vector processing unit. The VPU reads that column's V, computes the online softmax update and sends the running maximum, denominator and unnormalized weighted sum right. V also travels down to the next head with a one-clock delay. On a new block the original query and its saved attention state re-enter column zero. The arithmetic follows the [two-stage specification](report/report.tex#L164-L178) with FP16 inputs, dimension 128, serial FP32 dot-product accumulation and an explicit 1/√128 scale. The output consumer divides by the final denominator. That division is outside every cycle comparison here.

Four mechanisms make this implementation different from the [first two-stage prototype](STATIONARY_ATTENTION.md).

1. **Staggered serial MACs.** Each of L copies of the lower mesh sees an independent query for 128 clocks. The next context starts S = 128/L clocks later. Each column stores 128 halfwords in a circulating delay line, S elements between neighboring contexts. The first query in a pass supplies K from SRAM. Following contexts consume the preceding context's delayed K. A new pass overwrites the circulating stream while old queries still use its previous elements. Pauses in Q delivery leave the key moving. At N=32 the array makes 1,024 64-bit K reads across all 16 passes and both heads, independent of L.
2. **A streaming upper unit.** In the online update one rescaling factor is exactly one. Per component the [VPU](experimental/fast-vpu.md) chooses which term to multiply, rounds it and adds the other. At width W the VPU accepts a new score every 128/W clocks. A score enters VPU 0 at t. At t+9 its maximum and denominator launch VPU 1 with the waiting second score. VPU 0 starts producing numerator beats at t+12. VPU 1 starts consuming them at t+18. That six-clock separation determines the vector delay line. The paper's modeled seven-clock total latency has not been demonstrated.
3. **Concurrent state reads and writes.** The first VPU requests prior state at t+8. The second column completes its first outgoing beat at t+21. Because the difference is odd, even and odd beats can occupy separate single-port banks. The testbench checks every access, including the masked case. Each token has a Q bank per head. A repeated query has a minimum issue spacing of 128 clocks so two MACs never claim that Q bank simultaneously.
4. **Overlapped query loading.** After installing K and V, QSTREAM starts as soon as the first Q row is complete. Other queries enter separate SRAM banks as computation proceeds. Any missing query consumes an empty issue opportunity. The input still supplies just four FP16 elements per head per clock. Width beyond four helps on replays where Q is already resident.

## RTL measurements

Every row below uses two heads, two physical columns, the same input and output widths, and no external stalls. Each entry includes KV installation, query input, computation, turn bubbles and return of every full FP32 state. A context count L means **2 × H × L physical serial MACs**. The interleaved columns also have one W-lane VPU each per head. The cached comparison uses four lanes with a different reduction order.

| Isolated causal tokens | Cached W4 | L1 W4 | L2 W4 | L4 W4 | L8 W8 | L16 W16 | Cached / L16 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3,080 | 3,169 | 1,953 | 1,409 | 1,329 | 1,321 | 2.33× |
| 16 | 9,840 | 10,345 | 5,801 | 3,593 | 2,809 | 2,609 | 3.77× |
| 32 | 34,400 | — | — | 11,033 | 7,305 | 5,633 | 6.11× |

[Streaming captures](results/stationary/wave_qstream.csv) · [Cached captures](results/stationary/wave_control.csv) · [32-token wave](results/stationary/wave_long.csv) · [32-token control](results/stationary/wave_control_long.csv)

**How much is the schedule worth with arithmetic held fixed?** For N=16 and L=W=16, the [same array](results/stationary/wave_array.csv) takes 3,352 clocks with a drain between passes, 2,729 with overlapping passes, and 2,609 with Q streaming added. That isolates an 18.59% reduction from overlap and a 22.17% combined reduction. For L=W=4 the corresponding counts are 5,080, 4,073 and 3,593, a combined 29.27% reduction. These tests hold arithmetic resources fixed. Synthesis can remove control logic disabled by parameters.

Widening the VPU alone barely helps here. With N=16 and L=4, increasing W from 4 to 16 changes preloaded overlap timing from 4,073 to 4,049 clocks. The lower mesh still produces new scores at 32-clock intervals. At L=W=16 on 32 tokens, 93 empty slots during input cost 744 clocks, and Q bank reuse costs another 448. These are concrete opportunities to reduce latency.

### Numerical and interface checks

The integrated sweep covers 98 preloaded commands, 72 streaming commands and three longer commands. The controls add 41. The short cases use two isolated tail windows of SantaCoder activations plus selected random, tied and late-maximum tests. The 32-token cases use one isolated window at positions 2,016–2,047. No attention to preceding positions is included. Stressed commands use input gaps, output backpressure and reset during a partial transaction followed by retry.

The checker verifies every Q and K component at each context input, every score, every two-key prefix and all returned state words. The three 32-token arrays each computed 1,088 scores, applied 1,056 valid updates and produced the same output digest as the independent serial FP32 reference. The largest normalized error for the split design versus dense FP64 was 4.16 × 10⁻⁷ or less. The cached four-lane reduction has its own FP32 reference. Requiring identical hashes between different reduction orders would reject normal FP rounding. The internal pipelines assume uninterrupted service once a query starts. Only the external interfaces tolerate stalls.

## The cost of a shorter transaction

The **eight-token, one-head, L4 W4, QSTREAM** implementation with circulating K has 40 single-port 32 × 64-bit SRAM macros, 13,145 flip-flops and 149,301 logic cells including those flip-flops. Its 1,408-clock transaction splits into 552 exposed I/O clocks and 856 compute clocks. K and V are activations. Projection, model weights, MLPs, decode and user-visible latency are outside the experiment.

| One head, eight tokens | Clocks | Mapped area before gating, µm² | Estimated gated mW | Estimated nJ | Relative rate at control's power limit |
|---|---:|---:|---:|---:|---:|
| Cached W4 | 3,080 | 139,386 | 15.02 | 277.55 | 1.00× |
| Split L4 W4 vs cached | 1,408 | 301,740 | 40.37 | 341.03 | 0.494× |
| Paired cached W4 | 2,818 | 155,394 | 17.08 | 288.73 | 1.00× |
| Split L4 W4 vs paired | 1,408 | 301,740 | 40.37 | 341.03 | 0.578× |

At a common clock the split design has **1.05% more throughput per mapped area** than cached and **3.07% more** than paired. Whole tiles change that conclusion. A 1 mm² cell budget fits three split or seven cached copies, yielding 0.938× aggregate cached throughput given separate streams and no shared bandwidth limit. The power comparison grants one copy of each design enough area to fit and throttles the more power-hungry one. It does not measure fabricated silicon.

[Gate activity](results/stationary/score4_activity.csv) · [SRAM gate sensitivity](results/stationary/score4_power.csv) · [Control activity](results/asic/gated_power.csv) · [Clock budget](experimental/wave-clock.md)

The gate simulation replays both real input windows through mapped Nangate45 cells and verifies every external result against its RTL digest. The power model uses the higher window-average power at 1.1 V, a 6 ns reference period, 30 ps slew and zero incremental interconnect capacitance. It counts settled transitions and clock costs with Liberty data. SRAM clock-gate enable traces reproduced 3,328 reads and 2,048 writes per command. The Icarus gate test verified 10,752 pulses across both traces and checked memory readback. The calculation omits glitches, clock-tree distribution and routed wires. Frequency scaling holds voltage and leakage constant. Holding the cached limit of 15.02 mW brings the split clock down to 37.64 MHz. The split array needs to reduce its nominal power to about **23.80 mW** to tie that control at the same cap. Even ideal gating of flip-flop clocks throughout its 552 exposed I/O clocks would leave about 281 nJ per job.

The [physical input](experimental/asic/netlists/score4.json) retains the exact cells, ordered pin bits and top-level ports. A [connectivity audit](results/stationary/score4_graph.csv) checked the graph after removing debug-only aliases by re-emitting and re-importing structural Verilog. The [matched OpenROAD run](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49886009719) uses the same 840 µm square core, 6 ns constraint and 150 ps hold repair margin for circulating K and cached W4. Both have ungated memory clocks for routing. See the [physical report](experimental/native-results.md) for extraction and slack. A successful map or replay does not demonstrate timing closure.

## Can the same SRAMs replace the circulating key registers?

The four-context implementation starts one query every 32 clocks. Each serial MAC reads 128 elements, so at any instant four active contexts occupy four distinct 32-element segments. This gives a way to eliminate the 4,096-bit key delay line. Within each group of eight key banks, put the segment number in the bank selector and the key-pair number in the address. Keep the low bit of the bank selector for the two columns. One port per bank suffices even when old and new KV blocks overlap. The [STRIPE option](experimental/rtl/wave_array.v) retains Q motion, downward sharing across heads, the upward scalar score connection, both VPUs and the feedback schedule. Only local key delivery changes.

All [41 additional RTL commands](results/stationary/wave_stripe4.csv) matched the circulating implementation in clocks and FP32 results, including stalled commands and the 32-token test. The lower mesh still reads one shared key pair for all heads. Local 64-bit K reads rise from 256 to 1,280 for eight tokens and from 1,024 to 17,408 for 32 tokens. This costs **no additional external traffic** for these resident windows. The energy tradeoff may change as the active window grows.

| Eight tokens, H1, 166.67 MHz | Clocks | Flip-flops | SRAMs | Mapped µm² before gating | Gated mW | nJ per job |
|---|---:|---:|---:|---:|---:|---:|
| Cached W4 | 3,080 | 2,942 | 22 | 139,386 | 15.02 | 277.55 |
| Circulating K | 1,408 | 13,145 | 40 | 301,740 | 40.37 | 341.03 |
| Striped K | 1,408 | 9,116 | 40 | 277,298 | 31.76 | 268.27 |

The [striped map](results/stationary/resources_stripe4.csv) eliminated 4,029 flip-flops and 8.10% of the mapped area. On the higher-power input window, [flip-flop clock energy](results/stationary/stripe4_activity.csv) fell from 108.63 to 74.91 pJ per clock. The extra SRAM clock pulses cost about 2.20 pJ per clock in lost gating savings. All 12,800 enabled memory clocks across both traces passed the Icarus pulse and readback checks. At a common frequency, [estimated energy per job](results/stationary/stripe4_comparison.csv) fell 21.33% from the circulating design. The striped array leads cached W4 by 9.96% in throughput per mapped area at this frequency.

### What fits at the same area and power?

One striped array takes 277,436 µm² including SRAM clock gates. Two cached W4 tiles take 278,924 µm², a difference of 0.53%. Use the larger area as the budget. Allow either one or two cached copies, or one paired cached engine. Give each copy an independent stream and enough bandwidth. Allow unused copies to power off for free. Cap each active tile at 166.67 MHz, scale dynamic power with frequency and keep leakage fixed. The [budget sweep](results/stationary/stripe_budget.csv) chooses the fastest control at each cap. The table uses the higher-power real window at 30 ps and zero extra clock-gate load.

| Shared limit | Fastest control | Control jobs/µs | Striped jobs/µs | Relative rate |
|---:|---|---:|---:|---:|
| 15.02 mW | One cached W4 | 0.05411 | 0.03776 | 0.698× |
| 20 mW | Two cached W4 | 0.06032 | 0.06175 | 1.024× |
| 25 mW | Two cached W4 | 0.08418 | 0.08583 | 1.020× |
| 30.04 mW | Two cached W4 | 0.10823 | 0.11010 | 1.017× |
| 31.76 mW | Two cached W4 | 0.10823 | 0.11837 | 1.094× |

At **30.04 mW** the striped tile runs at a modeled 155.02 MHz and spends 272.83 nJ per job. Both cached tiles run at 166.67 MHz and spend 277.55 nJ per job. Just **25 extra clocks** or **0.426 mW** of extra nominal striped power would erase its 1.73% advantage. Across two windows and nine clock-gate slew and load settings, the lead ranges from 1.73% to 1.89% at each corresponding two-tile nominal cap. These settings vary only the SRAM gate model. Routing, realistic voltage scaling and host traffic could easily reverse the result. At 15.02 mW, leakage leaves just 53.17 MHz for the striped design. One full-speed cached tile is then substantially faster.

The [striped OpenROAD run](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49888354889) uses the same Nangate45 platform, timing targets and floorplan as the other two one-head designs. The [connectivity audit](results/stationary/stripe4_graph.csv) covers 138,481 logic cells and 40 memories. The two-copy control above is a replication model. The physical jobs route individual tiles with ungated memories. They do not establish a placed two-copy throughput advantage.

The [initial circulating design](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49886009719/job/153734205591) exhausted its hold repair allowance after 31,418 inserted buffers. A [retry of both split designs](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49889536474) raises only the hold buffer limit from 20% to 45%. The original cached control has the 20% limit. Count the repaired area and verify extracted timing before using any physical comparison. The 1.73% estimate above excludes those buffers.

## Beyond the small tile

The [28,185-request projection](experimental/wave-scale.md) uses Azure prompt lengths, with 8,819 code and 19,366 conversation requests. The longer schedules and paging are analytical. Only the short lengths above ran as integrated RTL. The finite array revisits KV prefixes once per query group. At 16 resident rows the modeled KV traffic is 94.05× the input KV payload. At 64 rows it falls to 23.89× and at 256 rows to 6.36×.

The [bandwidth sweep](results/stationary/wave_bandwidth.csv) charges 40 clocks per KV page in the table, services one shared external port, and grants the cached control full KV residency. The wave keeps each group's state local. The model stretches 16-byte input beats and 32-byte output beats to the delivered rate, including a separate 16-byte metadata beat. It allows Q issue overlap, charges whole KV prefixes and excludes stochastic contention, spills of the currently active group, row-buffer conflicts and power throttling.

| L4 W4 shared port | KV rows per token | Projected tie, bytes/clock | Rate vs cached at 1 byte/clock |
|---|---:|---:|---:|
| 16 resident rows | 94.05 | 0.781 | 1.18× |
| 64 resident rows | 23.89 | 0.189 | 2.33× |
| 256 resident rows | 6.36 | 0.044 | 3.07× |

Extra local storage costs silicon. These figures cannot be combined with the eight-token mapped area to claim a larger chip advantage.

## Research judgment

The demonstrated result is a working multi-pass array whose lower and upper pipelines overlap across KV block boundaries. The strongest evidence for the schedule is the 29.27% reduction at fixed arithmetic. The striped implementation turns that schedule into a concrete single-port memory layout. Its small estimated advantage at matched area and power warrants testing on longer prompts. The decisive follow-up is to route two cached engines together with shared input service, give both designs equally aggressive I/O overlap and clock gating, and measure energy per useful update with post-route activity. At 32 tokens, check the cost of the 17-fold increase in local K reads before extrapolating the small-tile energy result.

[Prior work and limitations](experimental/stationary-context.md) cover precedents for the loop order and recurrence. This experiment establishes feasibility and a bounded scheduling improvement. It does not establish priority or a phone-level performance gain.

## Reproduction

Use the [activation fixtures](experimental/activations.md), Icarus Verilog, NumPy and the [Nangate45 setup](experimental/asic-flow.md). On Windows add the portable Icarus library path to RTL commands and the portable Yosys directory to mapping commands as appropriate. The integration tests can run on synthetic inputs alone. The recorded control and power comparisons use the real fixtures.

~~~powershell
python -B experimental/rtl/check_interleaved_scores.py
python -B experimental/rtl/check_fast_vpu.py
python -B experimental/rtl/check_wave_control.py
python -B experimental/rtl/check_wave_control.py --long
python -B experimental/rtl/check_wave_array.py
python -B experimental/rtl/check_wave_array.py --stream
python -B experimental/rtl/check_wave_array.py --long
python -B experimental/rtl/check_wave_array.py --stripe
python -B analysis/wave_scale.py
python -B analysis/check_wave_scale.py
python -B analysis/wave_bandwidth.py
python -B analysis/interleave_resources.py --map qstream --retain
python -B analysis/interleave_resources.py
python -B analysis/check_interleave_resources.py
python -B experimental/asic/wave_activity.py capture
python -B experimental/asic/wave_activity.py replay
python -B experimental/asic/wave_physical.py
python -B analysis/wave_clock_budget.py
python -B analysis/interleave_resources.py --map stripe4 --retain
python -B experimental/asic/wave_activity.py capture --stripe
python -B experimental/asic/wave_activity.py replay --stripe
python -B experimental/asic/wave_physical.py --stripe
python -B analysis/stripe_budget.py
python -B analysis/check_wave_evidence.py
~~~

For byte-level comparisons use the [circulating source at a054992](https://github.com/Hstrauss1/MQA_Systolic/tree/a054992d5467e6ff4258f18451f0ae0918885fe7) for the score4 map and [striped source at 3dbe6f6](https://github.com/Hstrauss1/MQA_Systolic/tree/3dbe6f61c4786c921bf495d6b0be194299630a18) for stripe4. The default remains circulating K. Synthesis can change cell naming and optimization after adding the optional parameter.
