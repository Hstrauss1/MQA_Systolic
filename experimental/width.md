# Spending area on lanes or columns

**Long prompts often benefit more from keeping extra keys on chip.** For 8,192 tokens, switching from 256 eight-lane columns to 435 four-lane columns cut passes from 32 to 19, external traffic from 4.89 to 2.87 GB, and projected latency from 74.94 to 52.51 ms. At 512 tokens the eight-lane layout won, 0.483 versus 0.675 ms. These comparisons give the two designs the same **arithmetic PE cell budget**. The [connected-array follow-up](linked.md) prices the query and state registers this first comparison leaves out. Start there for design decisions.

![Projected relative throughput as a function of prompt length and memory interface](columns-vs-lanes.svg)

## What buying more silicon actually buys

Hold 32 heads and 256 columns fixed, run at a common assumed 200 MHz, and increase the number of adders and multipliers in each PE. These are modeled causal prefill times for the attention kernel. Every row uses the same spill strategy, 512 B/cycle external service, 8 MiB of carry storage, 16 banks, and full-width input feeds.

| Overlapped lanes | Clocks per update, RTL | Cell area per PE, µm² | Replicated PE mm² | 512 tokens, ms | 2,048 tokens, ms | 8,192 tokens, ms | 8,192-token energy subtotal, J |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 400 | 20,105 | 164.7 | 2.687 | 23.043 | 288.79 | 2.978 |
| 2 | 209 | 27,396 | 224.4 | 1.408 | 12.057 | 150.96 | 2.440 |
| 4 | 115 | 41,556 | 340.4 | 0.778 | 6.711 | 83.49 | 2.188 |
| 8 | 71 | 70,732 | 579.4 | 0.483 | 4.836 | 74.94 | 2.580 |
| 16 | 55 | 129,072 | 1,057.4 | 0.401 | 4.823 | 74.22 | 3.473 |

Area is the sum of mapped cell areas. Large totals illustrate scaling and say nothing about whether a layout would fit on one die. The energy column includes internal-net pin charging, active clock sink charging and nominal leakage only. **Cell-internal dynamic power is substantial** and excluded here. See [extended power analysis](internal-power.md) before using those numbers. See [fixed-column results](../results/width/fixed_columns.csv) for average power and continuously clocked sensitivity.

Increasing width from four to eight saved 10.2% of the 8,192-token time, with 70.2% more logic. Increasing it again saved 0.97% for another 82.5% more logic. For 512 tokens, the same eight-to-sixteen change saved 17%. At long context, the 8-lane bus was busy 90.4% of the time and output backpressure froze the pipeline for 31.1%. Busy time and stall time overlap.

## Extra columns versus wider lanes

The [reallocation sweep](../results/width/reallocate.csv) takes the exact mapped arithmetic area of 256 columns of each reference width. Every alternative receives the largest whole number of columns that fits. Across five widths under each cap, the fastest options were

| PE-only cap | 512 tokens | 2,048 tokens | 8,192 tokens |
|---|---|---|---|
| 340.42 mm² | 8 lanes × 150 cols | 4 × 256 | 4 × 256 |
| 579.43 mm² | 8 × 256 | 4 × 435 | 4 × 435 |
| 1,057.36 mm² | 16 × 256 | 8 × 467 | 4 × 795 |

The graph compares 4 and 8 lanes under the middle budget. Each of 64 lengths from 128 to 8,192, in steps of 128, was replayed at four memory settings. Each setting showed one change in winner along that grid. The first sampled four-lane win depends on memory service.

| Aggregate B/cycle | Queries per DMA transfer | Flatten first | Map modules first |
|---:|---:|---:|---:|
| 512 | 4 | 1,920 | 1,920 |
| 512 | 16 | 2,176 | 2,176 |
| 1,024 | 4 | 3,456 | 3,456 |
| 1,024 | 16 | 4,992 | 5,120 |

Each synthesis flow uses the area of its own 256 eight-lane columns as the cap. Modular mapping fits 434 four-lane columns. It agreed on the winner at 255 of 256 points. At 4,992 tokens in the most generous configuration, the nominal flat result differs by just 0.04%. These are sampled crossovers in a fixed schedule. Small margins can reverse. [Paired observations](../results/width/columns_vs_lanes.csv)

## What limits a wide PE

* **Input bandwidth.** At one pair per cycle per input stream, two, four, eight and sixteen overlapping lanes all measured 273 clocks per update. Four lanes need four Q/K pairs per cycle to sustain 115 clocks. Reducing the feed to two increases the interval to 147. With independent U/V input, the first U/V beat can prefetch during scoring. The test keeps a dedicated full-width result port. [70 RTL feed tests](../results/width/feed.csv)
* **Column count.** In a separate three-budget sweep of 85, 170 and 340 mm², 14 implementations competed under five feed widths and three lengths. Four lanes won 29 of 45 conditions, two won 13, and eight won three. The two synthesis flows agreed on 44 of 45. At 340 mm², full feed, 8,192 tokens, 4 × 255 took 85.05 ms compared with 152.87 ms for 1 × 528 and 130.30 ms for 8 × 150. A 256th four-lane column narrowly misses this cap. [Winners](../results/width/winners.csv) · [Modular](../results/width/modular/winners.csv)
* **Transfer size.** At 8 × 256 and 8,192 tokens, increasing FIFO depth from two to eight at four queries per transfer reduced 74.94 ms to 74.18 ms. Keeping the same enlarged queue capacity of 32 queries per direction but using two transfers of sixteen reduced time to 66.88 ms. Direction switches fell from 59,749 to 14,905. Increasing link bandwidth alone to 1,024 B/cycle took 54.71 ms. The extra queue capacity, launch registers and external link hardware have no area charge in this test.
* **Carry ports.** Increasing carry capacity from 8 to 128 MiB on the same 16 banks slowed that case to 83.84 ms despite fewer external bytes. With 32 banks and 128 MiB, it fell to 51.33 ms. This compares resources without pricing their implementation. [144 memory experiments](../results/width/memory_changes.csv)
* **Scheduling.** On the separate 340 mm² cap, 8,192 tokens and four lanes, the fastest tested policy was hybrid at 32 B/cycle, grouped at 128 and spill at 512. These choices use hindsight. With square-wave contention between 128 and 512 B/cycle and 2,048 tokens, the best static schedule per period preferred four lanes at all four periods. On that design, the first-transfer probe incurred a 0.21% aggregate penalty versus this static baseline, despite saving 10.88% at the longest period. [Constant service](../results/width/schedules.csv) · [320 varying jobs](../results/width/width_contention.csv) · [Burst study](width-bursts.md)

## What was implemented and measured

[The parameterized PE](rtl/attention_pe.v) processes one head and key at a time with FP16 inputs and FP32 state. The `w` family widens the value path only. The `b` family uses the extra multipliers and adders for the dot product as well. The `c` family also begins the next product while the adder completes the current sum. All use a five-stage exponential. For D dot lanes and W value lanes at d = 128, the no-stall interval is `15 + 128/D + D − 1 + 384/W`. With overlap the last term becomes `256/W + 1`. Partial dot sums reduce sequentially through lane zero. This limits further width scaling.

Across 3,892 RTL transactions, 139 distinct key updates replayed with and without stalls on each of 14 implementations, the largest absolute normalized error was 8.872 × 10⁻⁷ against dense FP64. Bitwise checks compare matching reduction orders, including overlap on and off. These tests have short contexts. See [long-stream checks](long-numerics.md) for the separate stress tests. [RTL results](../results/width/numerics.csv)

The [serial baseline](pe-results.md) documents arithmetic restrictions and the open research library. Both mapping flows use Yosys and ABC at the same Nangate45 typical corner, with explicit buffer repair. Flattening occurs before or after technology mapping. In the flat flow, register path estimates for 1, 2, 4, 8 and 16 overlapping lanes were 3.842, 4.049, 4.178, 4.324 and 4.307 ns. None of 28 buffered timing reports had clipped table lookups, overloads or unsupported cells. The system clock is an assumption, with no routed timing closure. Some non-overlap mappings preceded the addition of the optional overlap logic. The entire RTL matrix was checked again with the final parameterized sources. [Mapped costs](../results/width/mapped.csv)

The [event simulator](../analysis/experiment_width.py) substitutes the measured interval into a store-and-forward wavefront, with `(tile width + 32 − 1) × interval` depth. It skips future tiles, charges full diagonal rectangles, and prices repeated query reads, carry traffic, finite queues, row changes and turnaround. It assumes the last tile can exit early. These are separate assumptions from the [linked RTL](linked.md), which broadcasts KV to heads in parallel and drains every physical column. Both exclude the final division, model weights and non-attention work. Synthetic prompts and service rates are sensitivity tests.

## Power accounting

The [initial power model](power.md) uses settled mapped transitions and nominal leakage on synthetic queries. At the array clock the comparison charges every mapped PE for leakage over the whole job, net charging on each scheduled update, and clock-pin energy either on scheduled updates or continuously. It omits data pin loads at array boundaries. The two clock scenarios omit gating overhead. Neither provides total chip watts. With 340 mm² and 8,192 tokens, the four-lane estimate saves 0.939 J of these terms over one lane but adds 2.55 GB of external bytes. Equating these two effects gives 46.0 pJ per extra bit. This sensitivity is conditional on the partial accounting and ignores corresponding changes in on-chip traffic. [Array energy](../results/width/array_energy.csv) · [Break-even costs](../results/width/memory_break_even.csv)

## Reproduce

Use the toolchain and library hash in [PE setup](pe-results.md#reproduce), with Python assertions enabled. Use the Windows-specific options there when applicable. For the power steps also generate the original pipe and direct mappings and buffered estimates. The default analysis commands read and replace local files under `results/`.

```powershell
python -B experimental/rtl/check_width.py --jobs 4
python -B experimental/rtl/check_feed.py
python -B experimental/rtl/map_width.py
python -B experimental/rtl/map_width.py --modular
python -B experimental/rtl/power_pe.py pipe direct w1 w2 w4 w8 w16 b2 b4 b8 b16 c1 c2 c4 c8 c16
python -B experimental/rtl/power_check.py
python -B experimental/rtl/power_repeat.py
python -B analysis/experiment_width.py
python -B analysis/experiment_width.py --modular
python -B analysis/experiment_width.py --energy
python -B analysis/check_width_budget.py
python -B analysis/experiment_widen.py
python -B analysis/experiment_width_memory.py
python -B analysis/experiment_column_tradeoff.py
python -B analysis/plot_width.py
```
