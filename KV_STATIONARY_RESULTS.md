# How much does it cost to reuse a column?

The original multi-head design can save columns with a small **single-token decode** penalty at long context. **Causal prefill** behaves differently. Its unfinished queries must cross the reused columns again. The test also reveals a storage problem in long rows and a way to remove the score queues without changing outputs or completion time.

**The scaled 2×2 implementation loses to fused tiled attention.** At the same clock it delivers 0.5325× the throughput. The [post-route study](results/kv_stationary/physical.md) puts it at 0.6197× under a 15 mW engine cap, including 71.4% leakage for the array and 68.3% for tiled. Energy at the 83.33 MHz design clock is 316.55 nJ versus 197.48 nJ per four-token causal prefill. A comparison with a modern GPU would require its own matched workload and measurement protocol.

## 1. What ran

```text
                   K0,V0          K1,V1             Klast,Vlast
                     ↓              ↓                     ↓
  head h       [lower MAC] ─Q→ [lower MAC] ─Q→ ... [lower MAC]
                     ↑ score        ↑ score               ↑ score
  saved state → [upper V0] ───→ [upper V1] ───→ ... [upper Vlast] → O/l
        ↑                                                  │
        └────────── save unfinished (m,l,O) by head and query┘
  head h+1           ↓              ↓                     ↓
                  same KV, independent Q and running state
```

[Report](report/report.tex) · [Head layout](documentation/resources/mqa-designs/MultiHeaded.png) · [Feedback](documentation/resources/mqa-designs/ReuseModel.png) · [RTL](experimental/rtl/kv64_array.sv) · [Checker](experimental/rtl/check_kv64.py)

The main instance has four heads, sixteen columns, two passes, 128 elements per vector and four serial MAC lanes at each head-column intersection. Each pass installs one KV pair per column through the north edge. KV propagates down head rows and stays in place. The upper state moves right and is normalized only after the last applicable pass. A causal row skips entirely finished passes. The diagonal block still computes masked dots and forwards state unchanged for those keys.

Both Q paths passed nine runs each. Per path the checker compared **131,584 output words and 25,728 full state updates** bit for bit with a separate serial FP64 recurrence. It checked the dot results, saved states, ordering, lane spacing, one KV load across heads, causal masking, ties, extreme jumps, distinct heads, pauses, restart, dense attention and decode. The random causal case had 960 masked updates and 64 restores. The maximum absolute error against a second, differently ordered dense NumPy calculation was 1.78e-15 across the suite.

This is a clocked functional implementation with behavioral binary64 multiplication, addition and division. The dot is unscaled and multiply and add round separately. The reference uses 85-digit Decimal exponentiation rounded to binary64. The simulator uses a separate range-reduced fixed-point implementation, also checked on 5,495 exponential inputs. Bit equality is specific to the tested inputs and operation order. The seven-clock full-vector update, carry access and output bandwidth are modeled. They have no FP64 physical timing guarantee.

[Original regression](results/kv_stationary/verification.csv) · [Delayed Q regression](results/kv_stationary/aligned.csv) · [Exponential test](experimental/rtl/check_kv64_exp.py)

## 2. What the 14 clocks mean

Each row holds the same 32 logical tokens and four heads. Numbers are enabled clocks in simulation from the first KV beat through the last valid result. All three mappings produced identical output bits within each workload.

| Columns | Passes | Decode | Causal prefill | Dense prefill |
|---:|---:|---:|---:|---:|
| 32 | 1 | 484 | 1,476 | 1,476 |
| 16 | 2 | 744 | 2,216 | 2,728 |
| 8 | 4 | 1,264 | 3,696 | 5,232 |

For causal prefill with two passes, the last old Q launched at tick 1,120. Its state left the final head at 1,363. The new KV load covered ticks 1,364–1,491. Q restarted at 1,492 and the first upper PE consumed the restored state at 1,620. This gives **128 idle clocks before Q, 256 before the upper update**, and 340 clocks beyond the usual 32-clock launch interval. These intervals overlap and must never be added together. The local carry read was ready when the score arrived, exposing zero additional clocks.

The [original model](analysis/kv_reuse_model.py) adds 14 cycles per boundary for two exponentials and vector arithmetic. Continuing from an existing state requires no independent softmax merge in this implementation. Replacing 14 with 256 while also charging installation and dot fill would double count work.

For a pass with q active queries per head, the [measured controller model](analysis/kv64_projection.py) is

```text
128 install + (q - 1) × 32 issue + 128 dot + (H - 1) skew + C × 7 state + 1 tail
```

The equation matches all nine measured totals. The original code instead uses the packet interval for the column traversal, including 128 clocks per column for one decode packet. The two models can agree on relative penalties while producing very different absolute totals.

[Cycle evidence](results/kv_stationary/timing.csv) · [Boundary timestamps](results/kv_stationary/boundaries.csv)

### Extrapolation to 8,192 tokens, 64 heads

Each multiplier is relative to that column's own one-pass estimate. The two ideal columns use the measured recurrence. The bandwidth columns charge FP16 Q, KV and final output, with FP32 carry. Installation is serialized and execution overlaps perfectly with stream service inside each pass. These bandwidth floors are optimistic models. A 1 MiB carry budget spills the excess in both directions. It excludes the separate memory needed for KV, score buffers and other logic.

| Passes | Original decode model | Ideal decode | Ideal causal | Causal at 512 B/clock, all carry local | Same, 1 MiB carry |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.000× | 1.000× | 1.000× | 1.000× | 1.000× |
| 2 | 1.008× | 1.006× | 1.411× | 1.246× | 2.239× |
| 4 | 1.023× | 1.017× | 2.232× | 1.738× | 4.716× |
| 8 | 1.054× | 1.039× | 3.876× | 2.723× | 9.670× |
| 16 | 1.116× | 1.083× | 7.162× | 4.692× | 19.579× |

At 16 passes, decode needs only 32.5 KiB of carry, while causal prefill needs 243.75 MiB at peak. Reusing columns divides the installed KV capacity by P. It does not divide total SRAM or total silicon by P. These decode comparisons start cold. A one-pass machine that can keep KV hot across successive tokens has a further advantage.

[Projection sweep](results/kv_stationary/projection.csv)

### The waiting scores

In the original implementation, the dot arrives at column j after j hops. Its state arrives after 7j clocks. At a 32-clock query interval a separate queue there needs at least `min(q, ceil(6j/32))` slots, allowing simultaneous read and write. The sum grows quadratically with width for long prefill. The functional model uses conservative uniform rings. The estimates below give the original path credit for minimum queue sizes.

The alternative delays each Q hop to seven clocks. Score and state meet on the same edge and the PE checks their query IDs before consuming them. Launch spacing, pass order and per-head outputs stay unchanged. For the FP16/FP32 projection each Q link carries four 16-bit elements and four sets of 33 control bits. The table charges that metadata on both paths and charges the original queue only 32 bits per score, omitting its tags.

| Columns | Original link and queue bits divided by delayed link bits, long prefill |
|---:|---:|
| 16 | 0.19× |
| 256 | 0.71× |
| 512 | 1.27× |
| 2,048 | 4.63× |
| 8,192 | 18.07× |

This improvement applies to wide prefill arrays. Short rows and isolated decode favor the short Q hop. Registers and SRAM have different area and energy costs. A storage ratio cannot establish a silicon speedup. [Capacity audit](results/kv_stationary/alignment.csv)

## 3. Scaled physical test vehicles

These are **two-head, two-column** test vehicles at d = 128 and T = 4. They preserve shared KV and multi-pass feedback on the target. They cannot establish the layout, wire energy, queue area, bank conflicts or clock rate of the 4×16 or wider arrays. The hardware implements four FP32 update lanes at each site. This takes substantially more than the seven ideal clocks used above. The two-column machine uses the original short Q hop.

Both use finite FP16 inputs, FP32 accumulation, the same four-lane vector unit, sixteen lower multipliers and one final external normalization step. The emitted results are full unnormalized numerators and scalar state. The checker performs final division outside each tile. Neither tile includes DRAM, the external divider, the rest of the model, or a phone's system power. The target uses four interleaved serial MACs per site, rereads Q for unfinished queries and holds two KV pairs per pass. The fused control splits each dot into four SIMD partial sums with a tree reduction and schedules two queries per head concurrently. It stores all four keys and values once across both heads. Both engines dedicate eight 32×64-bit banks to KV. The array uses 24 total banks and the control uses 20.

Each checker verifies its own FP32 order bitwise and checks normalized results against dense FP64 on the same quantized operands. The orders differ. The maximum absolute errors across the respective suites were 1.76e-7 or less for the array and 1.30e-7 or less for the control. The six common input digests matched across engines.

| Simulated workload | Array clocks | Fused tiled clocks | Array throughput relative to tiled at the same clock |
|---|---:|---:|---:|
| Causal prefill | 862 | 459 | 0.5325× |
| Dense prefill | 1,078 | 693 | 0.6429× |
| One decode query | 514 | 381 | 0.7412× |

In the causal run, two installations and serial dot fills consume 328 clocks in aggregate. The subsequent upper-stage intervals total 534 clocks, including 160 for two masked bypasses and 374 for four pairs. **Even free startup leaves the upper stage alone 75 clocks behind the complete tiled job.** At fixed work the array would need 1.878× the tiled clock to tie on throughput. Overlapping the reload alone cannot close this gap.

[Array evidence](results/kv_stationary/kvphy.csv) · [Control evidence](results/kv_stationary/kvbase.csv) · [Array RTL](experimental/rtl/kvphy.v) · [Control RTL](experimental/rtl/kvbase.v)

### Mapped gates before placement

The [independent local gate replay](results/kv_stationary/gates.csv) used portable Yosys, the pinned Nangate45 library and the same causal request in both tiles. For each engine it matched the hash of all 1,040 emitted FP32 state words from its RTL. The bank counts below use enabled accesses. Standard cell area is the sum of Liberty areas. Macro area comes from the LEF outlines of the 32×64-bit memory models. Cell counts exclude later clock synthesis, routing repairs and whitespace.

| Engine | Logic (µm²) | SRAM (µm²) | Total (µm²) | Bank reads | Bank writes |
|---|---:|---:|---:|---:|---:|
| KV array | 219,332 | 54,848 | 274,180 | 2,432 | 768 |
| Fused tiled | 220,954 | 45,706 | 266,661 | 1,856 | 1,280 |

The array saves 512 writes and adds 576 reads. With only SRAM energy counted, the crossover requires one write to cost more than 1.125 reads. That excludes the logic, clock and leakage cost of the additional 403 clocks. Total mapped area increases by 2.82%.

The original routing jobs at commit `20936a2` had positive slack and zero routing violations, yet replay detected buffer loops on live address paths. Those results are excluded. Both new netlists give every output bit a separate physical driver (433 array, 409 tiled). This mapping change leaves the logical RTL untouched.

### Routed measurements and power estimates

The [array](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/52083979801) and [tiled control](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/52083979892) were both routed from `8a38384` in Nangate45 with a 1,440 µm square core, placement density target 0.43, metal 2–10 routing and a 12 ns clock. Both met setup and hold with zero reported routing violations. Their distinct routed netlists each reproduced all 1,040 output state words of the corresponding RTL. OpenSTA accepted all 649,427 array pin annotations and 635,241 control annotations.

| Same four-token causal job | KV array | Fused tiled |
|---|---:|---:|
| Routed design area | 0.37944 mm² | 0.36443 mm² |
| Setup / hold slack | 5.5574 / 0.0634 ns | 7.2394 / 0.0739 ns |
| Estimated power at 83.33 MHz | 30.60 mW | 35.85 mW |
| Energy at 83.33 MHz | 316.55 nJ | 197.48 nJ |
| Leakage at 15 mW | 10.70 mW (71.4%) | 10.25 mW (68.3%) |
| Projected frequency at 15 mW | 17.99 MHz | 15.46 MHz |
| Projected latency at 15 mW | 47.90 µs | 29.69 µs |
| Projected energy at 15 mW | 718.56 nJ | 445.32 nJ |

The genuine advantage is **14.6% lower estimated power at the same frequency**. The array needs 87.8% more clocks, so it spends 60.3% more energy at that frequency. At equal core allocation and 15 mW, tiled finishes 1.61× as many jobs per second. Occupied area is 4.12% larger for the array. Dividing by occupied area puts array throughput per area at 0.5952×. The same core outline controls the floorplan budget, while the actual occupied areas differ.

At 15 mW the break-even time is **534.22 array clocks** if energy per clock and leakage hold fixed. The upper stage alone takes 534. The SRAM sensitivity makes the threshold 532.46. Hiding every startup clock would barely tie the primary estimate and still lose the sensitivity check. A credible improvement must address the upper-stage service time too. Setting a different common cap cannot reverse the ranking within this fixed-voltage model.

These are OpenROAD/OpenSTA estimates on extracted parasitics. Power uses transitions between settled samples and clock activity. It omits unmodeled glitches, and the SRAMs use surrogate cells. The budget projection fixes leakage, voltage and switching energy per cycle, then scales frequency. Only the design clock was directly timed. The [full sensitivity report](results/kv_stationary/physical.md) preserves the primary-input and vectorless estimates as diagnostics. Their large disagreement with the replay underscores the value of validating switching inside the chip. [Raw records](results/kv_stationary/physical.json) · [Full precision](results/kv_stationary/physical.csv)

### Input contention

The raw clocks assume independent Q, K and V interfaces. The control requests Q and KV simultaneously on 64 clocks. The array separates their loads. The [link sensitivity](results/kv_stationary/shared_link.csv) replays the actual active input lanes through one ideal ordered feeder, charging one or more service clocks per logical clock and optionally prefetching into a finite FIFO. Outputs have a separate port. It models stalls in the trace and assumes perfect freezing. The physical tiles have no shared-link stall controller.

The array requests 5,120 input bytes versus 4,096 for the control. At 16 B/clock with 512 B of lookahead, they take 894 and 587 modeled clocks. The array loses at every combination of nine link rates and four buffer capacities.

### Why KV traffic gives the wrong answer

For four heads, assume FP16 Q, K, V and final output, with FP32 carry. Consider causal prefill with T = PC and A = CP(P+1)/2 active query positions summed over passes. The target reads each KV exactly once. Its excess above compulsory traffic, with all carry free, is **(A − T) × H × 256 bytes** of repeated Q. A simple tiled control holds C query positions across heads and streams the applicable KV prefixes. Its excess is **(A − T) × 512 bytes** of repeated KV. It needs C × (H × 776 + 512) bytes of local data storage. This fits all tested budgets. When H = 4 and P > 1, that construction already halves the extra bytes. The target can improve only if some assumption changes, such as the cost of obtaining Q again on chip.

The [trace study](analysis/kv64_traffic.py) uses the [28,185 prompt lengths](results/real/lengths.csv) from the [Azure trace](https://github.com/Azure/AzurePublicDataset/tree/77ed9f007086c68a9780a2091a1259523fef508d/data). It pads both engines to the same full column blocks. The tiled control can improve on the construction by choosing the number of simultaneous heads, query tile size and retained KV prefix separately for each length. This oracle minimizes bytes in the enumerated schedules. The target reserves replicated KV and minimum score payload, then uses remaining storage for carry. Neither model includes tag or control cost. The numbers below estimate aggregate external bytes for one layer.

| H = 4, C = 16 | Tiled KV bytes ÷ array KV bytes | Array total bytes ÷ tiled total bytes |
|---|---:|---:|
| 128 KiB | 38.64× | 21.65× |
| 512 KiB | 8.97× | 64.54× |
| 1 MiB | 4.30× | 89.04× |
| 4 MiB | 1.002× | 80.41× |

The ratios grow as tiled KV starts to fit locally and then decline as more carry fits. At 1 MiB the 16-column array ties on 179 one-pass prompts and moves more total data on 28,006. Removing every spill optimistically still leaves 23.02× the tiled total. This uses a fixed physical width across all prompt lengths. It differs from the earlier projection that holds P fixed and grows C with T. [All 12 settings](results/kv_stationary/traffic.csv)

### Related work and the claim worth testing

[FuseMax](https://arxiv.org/pdf/2406.10491#page=10) already describes fused tile schedules across epochs. [SystolicAttention](https://arxiv.org/pdf/2507.11331#page=6) combines attention phases within one array, including a schedule that preloads Q. [FlashAttention-4](https://arxiv.org/abs/2603.05451) evaluates a Blackwell-specific GPU kernel. The local fused control is an independent hardware implementation. Its clocks do not measure any of those published designs.

The publishable question is narrower than a speed record. For this particular two-level array, how much buffering can aligning the dot wave to the state wave remove once register energy, wiring and realistic vector throughput are included? Retiming itself is an established systolic design technique. The evidence here is a bound and a functional test of this mapping. The wide hardware test needed to establish an energy advantage remains open.

## Reproduction

Run at repository root with Python, NumPy and Icarus Verilog. The Windows standalone compiler takes an additional `--windows-library PATH` on each simulator command.

```sh
python experimental/rtl/check_kv64_exp.py
python experimental/rtl/check_kv64.py
python experimental/rtl/check_kv64.py --aligned
python experimental/rtl/check_kv64_timing.py
python analysis/kv64_projection.py
python analysis/kv64_alignment.py
python experimental/rtl/check_kvphy.py --csv results/kv_stationary/kvphy.csv
python experimental/rtl/check_kvbase.py --csv results/kv_stationary/kvbase.csv
python analysis/kv64_link.py
python analysis/kv64_traffic.py
python experimental/asic/platform_files.py
python analysis/kv64_gates.py
python analysis/kv64_physical.py
```

The last command regenerates the power report from checked-in job annotations. To fetch them again, use `python analysis/kv64_physical.py --fetch 52083979801 52083979892`. The two [physical workflow](.github/workflows/kv-route.yml) jobs retain the full layouts, extracted parasitics and switching evidence as temporary run artifacts. The repository keeps the compact records and reproduction scripts.

The local mapping used the optional `--portable PATH` with a YoWASP Yosys 0.71 distribution under `PATH/synth/yowasp_yosys` and the same Windows simulator argument. A native Yosys installation works without that option. Minor tool-version differences can change the cell counts. Compare netlist digests before treating two builds as identical.
