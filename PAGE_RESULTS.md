# Reloading KV pages on a two-column attention array

> Historical experiment, **not the target architecture**. See the [design report](report/report.tex) for the shared-head KV-stationary array.

## What overlap buys at fixed power

Refilling while computing raises dense throughput **39.84% at a common clock**, cutting cycles by 28.49%. At 15 mW the two schedules are effectively tied. They use almost the same energy per page. The overlapped design performs the work in fewer clocks, raising switching per clock and lowering its sustainable frequency.

| Routed measurement | Drain and refill | Overlapped refill |
|---|---:|---:|
| Occupied area including SRAM, µm² | 286,174 | 289,274 |
| Setup / hold slack at 6 ns, ns | +1.3431 / +0.1091 | +1.1998 / +0.0976 |
| Detailed router violations | 0 | 0 |
| Pin annotations with zero misses | 401,899 | 405,789 |
| 11 steady pages at 6 ns, mW | 43.36 | 56.85 |
| 11 steady pages at capped clock, MHz | 32.06 | 22.94 |
| 11 steady pages at capped clock, µs | 491.26 | 491.02 |
| Energy per steady page, nJ | 669.45 | 669.12 |
| Worst sampled clock at the cap, MHz | 31.36 | 22.37 |

These are model estimates from [routed drain and refill](results/cluster/page_power_49968469430.csv) and [routed overlap](results/cluster/page_power_49968979615.csv). The 0.05% steady latency difference is too small to distinguish with these models. At the two fixed clocks the overlapped tile delivers 0.995× the throughput of the simpler controller across 28,185 prompt lengths. Both would need the expanded cache to stay below roughly 80 MHz for a clear opportunity to win on those lengths.

## What actually runs

The lower array processes a query against a pair of keys. Four staggered dot products can be live in each column. Each completed score travels up to a vector processing unit. The upper path updates the running maximum, denominator and unnormalized output vector. The array keeps eight queries and their individual states on chip. After the last pair of a page, the next page reuses the same columns. Each query goes back to column zero with its saved state.

```text
           +------ saved maximum, denominator, numerator ------+
           |                                                  |
           v                                                  |
      [upper update 0] ---> [upper update 1] ----> save or retire
              ^                    ^
           score 0              score 1
              |                    |
  query --> [dot 0] -----------> [dot 1]
              ^                    ^
          striped K0           striped K1        V feeds the upper units
```

The useful change is **when the array lets a new KV pair overwrite an old one**. Waiting for the whole tile to drain wastes 408 clocks per dense page. The [overlapped controller](experimental/rtl/paged_overlap.v) tracks each pair's final use, withholds writes that conflict with an active bank and issues only when the next pair is complete. It still takes 32 launches at 32 clocks each to process the dense page. At full link service the refill fits inside that interval.

| Work with continuously ready ports | [Expanded cache](experimental/rtl/expanded_cache.v) | [Drain and refill](experimental/rtl/paged_wave.v) | [Overlapped refill](experimental/rtl/paged_overlap.v) |
|---|---:|---:|---:|
| One eight-key diagonal, clocks excluding start | 2,687 | 1,408 | 1,408 |
| Additional dense eight-key page, clocks | 3,680 | 1,432 | 1,024 |
| Last eight queries against 24 keys, clocks | 10,047 | 4,272 | 3,456 |
| All 24 queries, three commands including starts | 19,104 | 8,523 | 7,299 |
| Last eight queries against 128 keys, clocks | 57,887 | 22,888 | 16,768 |
| 64-bit SRAM reads for the 128-key command | 127,616 | 111,872 | 111,872 |
| 64-bit SRAM writes for the 128-key command | 72,192 | 40,448 | 40,448 |

The cleanest comparison of the refill policy is **1,432 / 1,024 = 1.398×** at a common clock on dense pages. The two wave designs have the same numerical results and SRAM access counts. The larger advantage against the expanded cache also reflects hardware specialization. Its two four-lane processing elements share arithmetic between scoring and vector updates. The wave separates those operations and skips multiplying the term whose online softmax coefficient is one.

### Is the cached baseline doing the same work?

Each implementation stores eight live queries, eight keys, eight values and eight sets of attention state using forty 32 × 64-bit single-port SRAMs (10 KiB). Each gets the same FP16 inputs and returns FP32 maximum, denominator and 128 numerator elements per query. The expanded cache broadcasts one key to two queries at once. It overlaps initial Q fill with computation, replaces keys during the final pair and emits completed pairs early. It has the same external payload as the wave over all 28,185 requests. This removes the earlier traffic advantage against a smaller cache.

The [cached PE](experimental/rtl/attention_pe.v) takes 115 clocks per launch. A dense page needs 8 keys × 4 query pairs. The causal diagonal needs 20 launches because each key reaches between one and eight queries and a launch serves two queries sharing that key. The no-stall tests achieve that issue cadence. Even allowing zero prime overhead and retiring the penultimate row under the final update leaves 256 KV clocks, 64 Q clocks, 20 × 115 clocks and 33 output clocks on the diagonal. That optimistic bound saves 34 clocks per command, 0.34% at three pages. A cache with different arithmetic, additional ports or independent keys could change this comparison.

The score reductions have different FP32 addition orders. The [command and prefill tests](experimental/page-lengths.md) check exact state words against the corresponding arithmetic order, then compare normalized results to a dense FP64 reference. The two 128-key implementations of the wave agree bit for bit. Maximum absolute normalized error on that command was 3.66 × 10⁻⁸ for the wave and 6.45 × 10⁻⁸ for the expanded cache. The complete 24-token prefill test checks all 3,120 words without a reset between commands. Other trials include a padded 19-token prompt, abort and restart, random stalls, ties and a late maximum.

## How to read the power experiment

The unit is a single FP16-input, FP32-state attention tile for one head of one layer. The budget covers estimated **average tile power** during the stated interval. The estimates include logic, SRAM models, the routed clock tree, extracted wire capacitance and leakage. They exclude external memory, interconnect outside the tile, final division, projections and the rest of the model. The test does not bound instantaneous peaks or establish phone-level power.

1. OpenROAD places, synthesizes clock trees, routes and extracts a separate design for each controller. Each uses the same 840 µm square core, 6 ns timing constraint and Nangate45 typical libraries. See the [flow](experimental/asic/flow.tcl) and [constraints](experimental/asic/constraints.sdc).
2. The [replay](experimental/asic/routed_activity.py) imports each **routed** gate netlist. It replays input traces from [two SantaCoder activation windows](experimental/activations.md), checks the payload, output digest, SRAM operations and cycle count, then counts transitions and high time at connected pins. Clock gates contribute full pulses. The clocks include implementation buffers. A settled binary sample per cycle misses glitches and analog effects.
3. [OpenSTA](experimental/asic/page_annotate.tcl) reads the routed Verilog and extracted SPEF. For each interval the [workflow](.github/workflows/page-power.yml) first solves at 6 ns with the original SRAM model and then with a power-only auxiliary arc. The stock traversal can ignore annotated SRAM read data. The auxiliary arc makes those transitions reachable and can also affect slew. Both estimates are retained. Only the original libraries establish timing. See the [electrical control experiment](experimental/route-audit.md).
4. A third solve changes the clock period, keeps voltage fixed and reapplies the same activity to the extracted circuit. It targets 14.99 mW, rounding the period up to a picosecond. The cap column uses the resulting tool report. A period chosen individually for a sample measures throughput on that sample. The trace projection instead uses the slowest of the seven validated frequencies per design throughout.
5. The seven samples are the complete 24-token prefill, a 128-key command, eleven interior page intervals of that command, and two 24-key commands with their individual middle intervals. The long interior interval starts at the first accepted beat of page 4 and ends immediately before page 15. It covers steady replacement including concurrent computation. It does not produce eleven independent sets of outputs.

The synthetic SRAM timing and energy tables, single corner and limited activation sample restrict the claim. A matched core gives each engine the same physical boundary. The occupied cell areas differ. A throughput-per-occupied-area check is informative even though fractional hardware copies cannot run. To make a fabrication claim, repeat with characterized memories, multi-corner timing and glitch-aware activity, validate all timing exceptions and include memory-system power.

## Why the old ranking changed

The earlier [eight-token study](STRIPED_ATTENTION.md) combined mapped dynamic estimates with routed leakage and a frequency cap. Replaying the archived eight-token circuits at their actual routed pins changes the answer. On the reuse input the shared-scalar striped tile takes 1,408 clocks at 46.30 MHz (30.41 µs). The rolling two-column control takes 2,849 clocks at 111.67 MHz (25.51 µs). The resulting **0.839×** supersedes the modeled 1.195× lead for that short case. See the [capped solves](results/cluster/page_power_49961382742.csv). The expanded eight-query cache and page replacement hardware are different circuits.
