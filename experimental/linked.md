# Connected MQA prefill experiment

15 December 2026 · RTL, mapped cells and array projections

**Build and compare two candidates.** A four-lane PE is the safer choice with a narrow local interface or long prompts on the fast external link. An eight-lane PE is faster on short prompts when each head can accept eight FP16 words per cycle. The decisive tradeoff is how many keys remain resident while the queries advance. More columns reduce passes. More lanes shorten each update. The [earlier arithmetic-only comparison](width.md) isolates those effects at a smaller per-column cost.

## Comparison with register storage included

The following configurations fit an illustrative **580 mm² logic budget** at 32 query heads. Total cell sums including broadcast buffers and the optional clock gates are 578.97 mm² for 187 four-lane columns and 577.83 mm² for 141 eight-lane columns. The 8 MiB carry SRAM, external interface, controller, DMA queues, final normalization, clock tree and physical design overhead are outside that budget. Neither design is a floorplan. Timings are projections of one causal attention prefill at d = 128 with an assumed 5 ns clock. They exclude the rest of the model.

| Prompt | Passes, 4 / 8 | Four lanes, ms | Eight lanes, ms | Lower latency | Four lanes, J | Eight lanes, J |
|---:|---:|---:|---:|---|---:|---:|
| 512 | 3 / 4 | 0.973 | 0.702 | 8 lanes | 0.059 | 0.047 |
| 1,024 | 6 / 8 | 2.787 | 2.431 | 8 lanes | 0.170 | 0.152 |
| 2,048 | 11 / 15 | 8.766 | 9.102 | 4 lanes | 0.541 | 0.539 |
| 4,096 | 22 / 30 | 30.753 | 35.588 | 4 lanes | 1.915 | 2.037 |
| 8,192 | 44 / 59 | 114.305 | 141.019 | 4 lanes | 7.158 | 7.920 |

The table assumes 512 B/cycle of aggregate external service and a separate 512 B/cycle local streaming interface **per direction**. Spill was the fastest of the three simulated schedules for both widths on these rows. At 8,192 tokens, four lanes read and wrote 6.71 GB externally versus 8.90 GB. They reduced latency by 18.9% despite needing more clocks per individual update. The same case at 128 B/cycle external service switched to grouped replay, 168.74 versus 168.38 ms, effectively tied.

Energy here is a **PE-only sensitivity estimate** with word gating and fill/drain bubbles charged like masked work. In the last row, the faster design averaged 62.6 W of modeled PE costs versus 56.2 W for the other design, yet finished with 9.6% less energy. Idle and masked activity are uncertain. Other energy terms can change that ranking. [Design points](../results/linked/design_points.csv) · [All schedules](../results/linked/replay.csv) · [Energy scenarios](../results/linked/array_energy.csv)

## The local interface changes the answer

![Lower-latency width under each interface and prompt length](linked-width.svg)

The [two-head RTL tests](../results/linked/ports.csv) stream Q and prior FP32 state into the first PE, then collect the final FP32 state through an independent output path. K and V stay in the array. At P FP16 words per head per cycle, it takes ⌈W/P⌉ clocks to assemble a Q beat and ⌈2W/P⌉ clocks to assemble or return a state beat. The first incoming state beat can prefetch during scoring. A staging register accepts a complete outgoing beat. Scalar metadata is separate.

| Words/head/cycle | Equivalent B/cycle per direction at 32 heads | Four-lane interval | Eight-lane interval |
|---:|---:|---:|---:|
| 1 | 64 | 397 | 393 |
| 2 | 128 | 209 | 209 |
| 4 | 256 | 115 | 117 |
| 8 | 512 | 115 | 71 |
| 16 | 1,024 | 115 | 71 |

Every rate returned identical payloads within a given width. Port throttling uses testbench beat timing. The physical adapters and their cost remain open. In [270 constant-rate replays](../results/linked/replay.csv) we used budgets of 340, 580 and 1,058 mm², two external service rates, five lengths, and the spill, group and hybrid schedules. For each geometry the static policy was chosen in hindsight. Sixteen banks each service 16 B/cycle. Local streaming can exceed carry SRAM bandwidth by staging transfers in finite queues.

* Four lanes won **28 of 30** comparisons with a 256 B/cycle local interface, and **11 of 30** at 512 B/cycle. These counts reuse four-lane observations because the measured interval is identical. The smaller and larger budgets fit 110 versus 83 and 342 versus 258 columns, respectively. The [winner table](../results/linked/winners.csv) uses the ungated PE plus KV store costs. Gate and broadcast costs were checked separately at the 580 mm² point.
* At the 580 mm² budget and a 512-token prompt, shrinking the local port to 256 B/cycle changed the eight-lane time from 0.702 to 1.087 ms, reversing the winner. Changing the external bandwidth is a separate experiment.

## Bursty service can reverse a close comparison

The [paired replay](../analysis/linked_bursts.py) holds the local interface at 512 B/cycle and uses the same 580 mm² geometries. A seeded two-state process switches between 128 and 512 B/cycle externally. The mean duration of one slow-plus-fast pair is 32,768 clocks. Each of 16 traces per condition is shared between all widths and policies. The serialized KV load advances the service calendar. The 128 and 512 constant controls reproduce the corresponding earlier runs exactly.

| Prompt | Slow share | Mean B/cycle | Four-lane speedup, constant | Bursty | Bursty, held out |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 25% | 416 | 1.088× | 1.068× | 1.065× |
| 2,048 | 50% | 320 | 1.083× | 0.984× | 0.979× |
| 2,048 | 75% | 224 | 0.950× | 0.915× | 0.915× |
| 8,192 | 25% | 416 | 1.243× | 1.237× | 1.239× |
| 8,192 | 50% | 320 | 1.104× | 1.015× | 1.016× |
| 8,192 | 75% | 224 | 0.990× | 0.994× | 0.994× |

Speedup divides eight-lane cycles by four-lane cycles. Below one favors eight lanes. The full-sample columns select one static schedule per design and condition. Held-out results use the first eight traces to choose that schedule and the other eight to score it. The 2,048-token, 50% slow comparison reverses while keeping the same schedule choices for each design. Differences near parity need more traces and real workloads. [Summary](../results/linked/burst_summary.csv) · [Paired replays](../results/linked/bursts.csv) · [Broader arithmetic-only study](width-bursts.md)

## Hardware and checks

[linked_array.v](rtl/linked_array.v) instantiates one stationary KV store per column, with a local address from the first head. All heads see the same KV data. Each [buffered PE](rtl/linked_pe.v) holds one query and its previous numerator, maximum, denominator and remaining valid-key count. It reads each old query word before accepting the next query's word on the same edge. Numerator writes trail their corresponding reads. The first column consumes the external data directly.

* Each slot advances the pipeline by one column. A masked position forwards the preceding maximum and denominator unchanged and passes the numerator through a two-entry bypass. Padding and the unused tail still consume cycles. Slot metadata stays stable through the done handshake. Backpressure synchronizes the whole row.
* The [testbench](rtl/tb_linked_array.sv) stores returned intermediate state and recirculates unfinished queries for the next physical pass. Tests include singleton, exact-width, partial, tied, late-maximum, stalled and reset-aborted transactions. [The checker](rtl/check_linked.py) compares every valid state after each pass against independently recomputed dense FP64. It also checks output stability, per-head synchronization, slot counts and exact stalled versus unstalled payloads.
* **60 connected runs passed**, covering 1,584 returned head states for 2 heads × 3 columns at 2/4/8/16 lanes and 4 heads × 4 columns at 4/8 lanes. The largest absolute normalized error was 6.71 × 10⁻⁷. The largest connected test used 14 tokens. Multi-thousand-key numerical tests used an individual PE and found genuine failures on adversarial inputs. See [long-context numerical audit](long-numerics.md).
* With C columns and N queries in a pass, the no-stall compute duration was exactly `(N + C − 1) × interval`. The testbench took `128/W` additional load cycles per new KV pair. The [connected event model](../analysis/experiment_linked.py) also charges those cycles after external DMA. It retains the [earlier channel assumptions](adaptive.md), including a logical 64 KiB row, 24 cycles per open, 8 cycles per turnaround, and two four-query buffers per direction. The model replays the mathematical schedule. A complete DMA and carry subsystem has yet to run against the array in RTL.

[Returned states and timing](../results/linked/numerics.csv) · [Clock-gating checks](../results/linked/gating.csv) · [Operand-isolation checks](../results/linked/isolation.csv)

## Area and timing

Yosys and ABC mapped the edge PE, buffered PE and shared 4,096-bit KV store separately using the [same research library and corner](pe-results.md#area-and-timing-estimates). All local storage in these components maps to flip-flops. Column count fits the largest C with `H × (edge + (C − 1) × buffered) + C × KV` within the indicated budget.

| Width | Arithmetic only, µm² | Edge, µm² | Buffered, µm² | Per-column KV, µm² | Buffered register path |
|---|---:|---:|---:|---:|---:|
| 4 | 41,556 | 44,641 | 95,662 | 34,784 | 4.291 ns |
| 8 | 70,732 | 74,969 | 127,151 | 34,352 | 4.342 ns |

The [broadcast timing check](rtl/check_broadcast.py) connects a mapped PE's K/V addresses to the store and feeds the data back to the PE. It adds 31 copies of the measured input capacitance to represent 32 identical heads. A BUF_X4 would exceed its limit on 20 of 128 buffered four-lane drivers and 42 of 256 eight-lane drivers. Using a BUF_X8 on every bit gave **zero overloads or clipped delay lookups** in the four tested mappings. Peak data load was 276.8 fF. The longest modeled register path was 4.342 ns. Each store needs 443 or 885 µm² of these additional buffers. No wires, physical fanout tree, cross-column timing closure, skew, hold analysis or clock gating checks are included. A 200 MHz routed array has not been demonstrated. [Timing data](../results/linked/broadcast.csv)

## Energy experiments

The [cell-internal analysis](internal-power.md) supplements the [pin-only baseline](power.md). We used one repeated KV and 12 different queries with 16 earlier keys, a common 5 ns clock, 1.1 V, 30 ps input slew and sampled settled activity on the mapped buffered PE. A warmup slot precedes measurement. The two input patterns are uniformly active and uniformly masked.

| Per buffered PE slot | 4 lanes | 8 lanes |
|---|---:|---:|
| Active modeled subtotal | 11.761 nJ | 9.065 nJ |
| Masked modeled subtotal | 11.812 nJ | 9.125 nJ |
| Clock pins and internal clock energy as share of active | 61.5% | 54.7% |
| Active with projected word gating | 6.106 nJ | 5.580 nJ |

**Word-level clock gating.** An optional low-transparent clock enable per Q and U word was implemented in RTL. Twenty paired cases matched the full-clock payload and cycle counts. Assertions counted one clock per stored word per slot, including random stalls. The [gate-cost model](rtl/clock_words.py) charges one CLKGATE_X2/X4 for each four-lane Q/U word, or X4/X8 at eight lanes. It interpolates enable, clock and output transition costs, charges the gate input load and nominal leakage, and retains active DFF pin loads. Skipped clocks on 6,144 otherwise stationary bits use the mean of the two stationary DFF states. Added gate cell sums were 264 and 183 µm². Estimated savings were 48.1% and 38.4% per active slot. These are analytical deltas to the original mapping. They omit decode, any mux removal, changed D switching, clock distribution and slew differences. The gated implementation needs library-cell insertion and physical verification. [Per-word costs](../results/linked/word_gates.csv) · [Per-slot results](../results/linked/word_energy.csv)

**Operand isolation.** A separately mapped four-lane variant forces discarded arithmetic inputs to zero while forwarding the real payload. Forty baseline and isolated RTL runs matched across two widths. For four lanes it cost 0.53% more cell area. The nominal register path rose to 4.366 ns. It reduced the masked estimate from 11.812 to 9.359 nJ while increasing the active estimate from 11.761 to 11.844 nJ. The two uniform traces imply break-even at about 3.3% masked work. With fill and drain given no savings, the 580 mm² four-lane spill projection saved 3.49% at 512 tokens but lost 0.22% at 8,192. Giving bubbles masked-like activity instead yielded 10.16% and 0.65% savings. These comparisons keep geometry fixed and do not combine isolation with word gating. [Isolated mapping](../results/linked/quiet4_estimate.csv) · [Energy](../results/power/internal/quiet4.csv) · [Sensitivity](../results/linked/isolation_sensitivity.csv)

**Array extrapolation.** One live head-key update is useful work. Real queries crossing padded columns are masked work. Pipeline fill and drain are empty slots. The projection counts active or masked data switching in each occupied slot, charges clock and leakage for the full duration, and tries both zero and masked-like switching on empty slots. It approximates the first PE with the buffered profile but only gives storage clock savings to buffered columns. KV banks, broadcast, queueing circuits, interconnect, SRAM, DRAM, glitches and final division remain unpriced. The measured trace is short, and representative model activations could change the results. Use these numbers for prioritizing experiments, not for a chip power specification.

## Next decisions for a paper

1. **Test one primary hypothesis.** Holding total area and external bandwidth fixed, measure how many columns are worth trading for extra arithmetic lanes as context length increases. Compare against an equally provisioned tiled online-softmax engine with matched arithmetic, mask policy and memory ports. The current experiment compares variants of one design.
2. **Fix and retest precision.** Compare a small block merge against compensated or wider carry accumulation, price its registers and merge cycles, then test real model activations. Dot-product cancellation requires a separate change in summation order or precision.
3. **Validate the memory implementation.** Map the 6,144 payload bits per buffered head into a suitable memory or gated register file. Verify read-before-write behavior and cost the input/output queues. Route the four- and eight-lane candidates at the same corners, including clock-gating checks and routing congestion.
4. **Replay held-out workloads.** Use real service traces and application lengths before choosing a fixed configuration or building adaptive hardware. Report latency, energy per prompt, throughput per area and error distributions. Keep the unsuccessful cases. These experiments establish a design tradeoff and leave a novelty or accelerator superiority claim open.

## Reproduce

From the repository root, follow the [width prerequisites](width.md#reproduce) for Python, Icarus, Yosys and the Nangate45 typical library. Append `--windows-library ..\mqa-systolic-review\iverilog\Library` to the Icarus invocations on this installation and `--node-wasi ..\mqa-systolic-review\yosys.cjs` to mapping. Run the standalone [power experiments](internal-power.md#reproduction) before the full power checks.

```powershell
python -B experimental/rtl/check_linked.py
python -B experimental/rtl/check_linked.py --isolation
python -B experimental/rtl/check_linked.py --gating
python -B experimental/rtl/check_linked.py --ports
python -B experimental/rtl/map_linked.py
python -B experimental/rtl/check_broadcast.py
python -B experimental/rtl/power_internal.py --save-linked link4 link8 quiet4
python -B experimental/rtl/power_internal_clock.py
python -B experimental/rtl/power_internal_check.py
python -B experimental/rtl/clock_words.py
python -B analysis/experiment_linked.py
python -B analysis/experiment_linked.py --energy
python -B analysis/check_linked_budget.py
python -B analysis/linked_bursts.py
python -B analysis/plot_linked.py
```
