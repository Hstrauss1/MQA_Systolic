# KV-Stationary MQA Accelerator

**[Start with the original array results](KV_STATIONARY_RESULTS.md)** · [Routed power comparison](results/kv_stationary/physical.md) · [FP64 verification](results/kv_stationary/verification.csv) · [Pass-boundary trace](results/kv_stationary/boundaries.csv)

The [design report](report/report.tex) and [drawings](documentation/resources/mqa-designs/) define a multi-head array. All head rows share one KV load per pass. Each column holds one key and its paired value throughout that pass. Unfinished queries return to column zero with their saved state after the columns reload.

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

## Historical full-page experiment (not the target architecture)

**[Post-route power and full-page results](PAGE_RESULTS.md)** · [RTL tests and 28,185 prompt lengths](experimental/page-lengths.md) · [Activity audit](experimental/route-audit.md)

The array reloads successive key and value pages into the same columns and feeds each query back with its saved state. Overlapping the refill cuts dense-page execution from 1,432 clocks to 1,024. The two schedules consume almost identical estimated energy per page at 15 mW.

## Historical striped SRAM model (not the target architecture)

**[Read the 15 mW study](STRIPED_ATTENTION.md)** · [Physical results](experimental/native-results.md) · [Bank mapping proof](experimental/stripe-banks.md) · [28,185 prompt lengths](experimental/clocked-lengths.md) · [Related work](experimental/stripe-literature.md)

The early eight-token model estimated a 19.5% lead. Routed activity subsequently put this tile at **0.839×** the rolling control on the reuse input at 15 mW. The [updated study](PAGE_RESULTS.md#why-the-old-ranking-changed) explains the reversal.

## Earlier interleaved prototype

**[Interleaved MACs below streaming attention VPUs](INTERLEAVED_ATTENTION.md)** · [RTL](experimental/rtl/wave_array.v) · [32-token results](results/stationary/wave_long.csv) · [Power](results/stationary/stripe4_comparison.csv) · [Matched area](results/stationary/stripe_budget.csv) · [28,185 prompt lengths](experimental/wave-scale.md)

The two-head, 16-context prototype takes 5,633 clocks for 32 isolated causal tokens versus 34,400 for cached W4 at the same clock. This 6.11× ratio uses more arithmetic. Overlapping passes and streaming queries save 29.27% of clocks at fixed arithmetic on the four-context, 16-token design.

On the smaller eight-token, one-head tile, striping keys across existing SRAMs reduces estimated energy from 341.03 to 268.27 nJ. One striped array fits within the mapped area of two cached W4 tiles. Its projected aggregate rate is **1.017×** those two tiles at their combined 30.04 mW cap. At the 15.02 mW single-tile limit it delivers **0.698×** one cached tile. These estimates use gate replay and frequency scaling. [Physical results](experimental/native-results.md) are reported separately.

## First split MAC and VPU prototype

**[Original systolic design and RTL results](STATIONARY_ATTENTION.md)** · [June report](report/report.pdf) · [MAC and VPU drawing](documentation/resources/mqa-designs/FinalOutVector.png) · [Cycle trace](results/stationary/score_events.csv)

Q travels right, K and V stream down through the heads, and each MAC sends a scalar score up to its own VPU. The VPUs pass online attention state right. On the next KV block each unfinished query re-enters the first column with its saved state.

The two-head, two-column RTL ran four passes over eight tokens in **3,114 clocks**, down from **3,960** with serialized handoffs. The 21.36% cycle reduction compares schedules on this small array. It does not establish an advantage against tiled attention at matched area and power.

## Historical query-stationary experiment (not the target architecture)

**[Research report — Filling the causal triangle with alternating key streams](CLUSTERED_ATTENTION.md)**

[Mobile inference and prior work](experimental/mobile-inference.md) · [RTL](experimental/compact.md) · [28,185 requests](experimental/cluster-pipeline.md) · [Power](experimental/power-frontier.md) · [ASIC results](experimental/native-results.md)

The alternating schedule reaches the arithmetic work bound for lengths divisible by twice the column count. Four-column RTL takes 4,170 clocks versus 4,301 for aligned dual broadcast on a 16-token tile. Under the lower power ceiling in each pair, gate replay estimates that direct read trails dual by 1.93% with one head and leads by **0.38% with four**. Only 0.389 mW of extra cost at the reference clock would erase the four-head lead. That pair has yet to be routed.

At 32 heads the eight-lane model projects 3.6356 versus 3.7062 ms per causal prefill layer across 28,185 Azure prompt lengths. The 1.94% throughput advantage at a 120 W ceiling falls to 0.16% at 90 W. These numbers rely on projected hardware budgets. The [one-head physical runs](experimental/native-results.md) use a different size, activity model and clock.

**Earlier studies** · [Cached attention and the original 5.6% gap](experimental/implementation.md) · [Physical flow](experimental/asic-flow.md) · [SRAM clock gating](experimental/sram-gates.md) · [Direct reads](experimental/direct.md)

**[Implementation study and full speedup tables](experimental/system-study.md)** · [Production lengths](experimental/real-workloads.md) · [SantaCoder CPU and RTL replay](experimental/activations.md) · [FPGA place and route](experimental/fpga.md) · [Blockwise correction with SRAM](experimental/combined-map.md)

Across 28,185 Azure prompt lengths, the four-lane SRAM model projects 16.79× over dense materialized attention, 9.35× over causal unfused attention and 1.18× over serial tiled attention. Cached eight-lane tiling projects 5.6% lower latency than the fastest linked array. These are attention-only model estimates. The routed experiments cover individual PEs and isolated broadcasts.

**Earlier experiments** · [Connected multi-head RTL and projected latency](experimental/linked.md) · [Long-context accuracy failures](experimental/long-numerics.md) · [Cell-internal power](experimental/internal-power.md) · [Wider PEs versus more columns](experimental/width.md)

Including register storage, a 580 mm² logic budget fits 187 four-lane or 141 eight-lane columns. The fast-interface model favors eight lanes at 512 tokens and four lanes at 8,192. Bursty service can reverse close comparisons. Large arrays are projections. Connected RTL was exercised up to four heads by four columns.

[Floating-point PE, mapped area and timing](experimental/pe-results.md) and [time-varying memory contention](experimental/contention.md). The first-transfer policy lost 1.12% in aggregate against a static choice per hardware, length and period. The serial PE is much slower than the earlier array assumptions.

[Adaptive prefill scheduler and RTL reproduction](experimental/adaptive.md). The earlier 8.97% saving applies to bandwidth varying between jobs and staying constant within each job.

> **Experimental update, December 2026.** See the [prefill and decode experiments](experimental/README.md) for the current evaluation and rerun instructions. The original course write-up below and its figures describe earlier assumptions. In particular, the 2.3% overhead is specific to one flat decode schedule. The quadratic throughput and equal-silicon claims are unsupported. The updated causal sweep skips future tiles on the reference side, corrects KV service and reports live state separately. It no longer reproduces the original headline ratios.

**Course:** CSEN 318 — High-Performance Computer Architecture, SCU Spring 2026  
**Author:** Hudson Strauss

---

## Overview

Analytical performance model of a custom 2D systolic array for Multi-Query
Attention (MQA) inference. Keys and Values are loaded once into array columns
and remain stationary; Query vectors stream left-to-right computing an inline
online softmax at every column. Validated against SCALE-Sim cycle-accurate
simulation for the Q·K compute stage.

**The headline numbers look extraordinary.** Against a naive unfused baseline,
KV-stationary achieves up to **511× speedup** at T=8192 — because the unfused
baseline must write and re-read an H×T² score matrix (17.18 GB at T=8192),
while KV-stationary computes online softmax inline and never materialises it.
Strip that score-matrix artifact and the honest number is **~65×**, driven
entirely by eliminating the score-matrix DRAM round-trip.

**The hard limit is silicon cost.** The array needs one column of PEs per KV
token: PE count and on-chip SRAM both scale **linearly with T**. At T=8192
that means 524K PEs and 128 MB of SRAM — roughly 20 mm² of die area.
Against a fused FlashAttention baseline on equal silicon, KV-stationary
achieves only **~1×** at commodity 512 B/cycle bandwidth, because both
architectures are pinned to the same 273 MB DRAM floor.

**The exit from that trap is the multi-pass re-use scheme.** Running P passes
over T/P physical columns reuses the same array P times — delivering P× smaller
chip and P²× better area-normalised throughput. Critically, the latency overhead
is sub-linear: at T=8192, P=4 costs only +2.3% more cycles than a chip 4×
larger, because the pipeline drain already dominates at large T. This makes
the validated T=2048 silicon a practical substrate for T=8192 inference.

---

## Prerequisites

```bash
# 1. Install this repo as a package (provides the scalesim import)
pip3 install -e /path/to/MQA_SCALE_SIM

# 2. Python dependencies
pip3 install numpy matplotlib

# 3. LaTeX (to recompile the report)
#    brew install --cask mactex   (macOS)
```

---

## Repository Structure

```
MQA_SCALE_SIM/
│
├── analysis/                     # All project Python — run scripts from here
│   ├── kv_stationary_model.py    # Core analytical pipeline model (wavefront fill)
│   ├── kv_reuse_model.py         # Multi-pass silicon re-use extension
│   ├── baseline_mqa_model.py     # Roofline baseline (fused / unfused FlashAttention)
│   ├── mqa_correctness.py        # Numerical correctness check for online softmax
│   │
│   ├── validate_lower_mac_sweep.py   # SCALE-Sim Q·K GEMM validation (29 configs)
│   ├── validate_sweep_scalesim.py    # Wavefront fill validation (40 configs)
│   ├── prefill_element_streaming.py  # Per-config cycle breakdowns
│   ├── reuse_full_sweep.py           # 750-row BW × lmc × T × P analytical sweep
│   ├── generate_scalesim_topology.py # Write SCALE-Sim topology/config files
│   │
│   ├── plot_prefill_corrected.py  # figs 1–3, 5, 7
│   ├── make_corrected_figs.py     # figs 4, 6, 13–16
│   ├── make_reuse_figs.py         # figs 7–12 (re-use model)
│   ├── make_reuse_plots.py        # plots A, B (decode sweep)
│   ├── make_prefill_plots.py      # plots C–F (causal prefill)
│   └── make_results_figs.py       # figs 17–20 (core results)
│
├── results/
│   ├── data/                      # Validated CSV outputs
│   │   ├── validate_lower_mac_sweep.csv    # 29-config SCALE-Sim vs analytical
│   │   ├── validate_sweep_scalesim.csv     # 40-run wavefront fill validation
│   │   ├── prefill_element_streaming.csv   # Cycle breakdowns per config
│   │   └── reuse_full_sweep.csv            # 750-row full sweep
│   ├── figures/                   # All publication figures (26 PNGs)
│   └── rundir-accelergy/          # Accelergy energy estimation output
│
├── report/
│   ├── report.tex                 # LaTeX source (14 pages)
│   ├── bib.bib                    # Bibliography
│   └── report.pdf                 # Compiled PDF
│
├── documentation/
│   ├── kv_stationary_architecture.html   # Interactive architecture diagram
│   └── resources/mqa-designs/            # Architecture diagram PNGs
│
├── old_dwell_model/               # Archived superseded work (dwell fill model)
│   └── old_plots/                 # Old figures from dwell-model era
│
├── scale/                         # Python virtual environment (SCALE-Sim)
├── scalesim/                      # SCALE-Sim package source (editable install)
└── scalesim_base/                 # All other SCALE-Sim infrastructure
    ├── configs/    topologies/    layouts/
    ├── scripts/    submodules/    code-examples/
    ├── CPP__Simulation/           verify_outputs/
    └── scalesim_artifacts/        # Base repo READMEs, Makefile, shell scripts
```

---

## Reproducing the Results

All scripts are run from the `analysis/` directory.

```bash
cd analysis/
```

### Step 0 — Verify online-softmax correctness
```bash
python3 mqa_correctness.py
# Expected: All correctness checks passed
```

### Step 1 — SCALE-Sim lower-MAC validation (Table 1 in report)
```bash
python3 validate_sweep_scalesim.py
# Writes ../results/data/validate_sweep_scalesim.csv
# Runtime: ~5–15 min (40 GEMM configs, requires SCALE-Sim installed)
```

### Step 2 — Full BW × lmc × T × P sweep
```bash
python3 reuse_full_sweep.py
# Writes ../results/data/reuse_full_sweep.csv (750 rows, analytical only)
# Runtime: < 10 seconds
```

### Step 3 — Generate all figures
```bash
python3 plot_prefill_corrected.py   # figs 1–3, 5, 7
python3 make_corrected_figs.py      # figs 4, 6, 13–16
python3 make_reuse_figs.py          # figs 7–12
python3 make_reuse_plots.py         # plots A, B
python3 make_prefill_plots.py       # plots C–F
python3 make_results_figs.py        # figs 17–20
# All output → ../results/figures/
```

### Step 4 — Compile the report
```bash
cd ../report
pdflatex report.tex && biber report && pdflatex report.tex && pdflatex report.tex
# Output: report.pdf (14 pages)
```

---

## Key Results

| Metric | Value |
|--------|-------|
| SCALE-Sim fill (measured) | ~2.5 cycles/column |
| Prefill bottleneck at 512 B/cycle | DRAM-bound (both KV-stat and Flash) |
| KV-stat vs fused Flash, equal silicon | ~1× (same DRAM floor) |
| KV-stat vs unfused baseline (T=8192) | ~65× (score-matrix DRAM eliminated) |
| Best per-MAC speedup (compute-bound) | ~3.5× (lmc ≤ BW/128, large T, large P) |
| Multi-pass latency overhead (P=4, T=8192) | +2.3% vs full array |
| Energy vs 2-GEMM baseline (decode) | 3.2× lower (Accelergy + CACTI, analytical) |

---

## Hardware Parameters

| Parameter | Value |
|-----------|-------|
| Query heads H | 64 |
| Head dimension d | 128 |
| Precision | FP16 (2 B/element) |
| DRAM bandwidth | 512 B/cycle (commodity); sweep covers 512–2048 |
| Upper PE MAC width | 128 |
| Exp lookup latency | 4 cycles |
| lmc balance point | ≈ BW/128 (= 4 at 512 B/cycle) |

---

## Model Boundaries

- **SCALE-Sim validates only the lower-MAC Q·K GEMM** at infinite bandwidth.
  Full pipeline timing (DRAM service, upper PE) is roofline-analytical.
- **Upper PE (exp unit, V accumulation) is not hardware-validated.**
  The 4-cycle exp latency is an architectural assumption.
- **Decode is not SCALE-Sim validated.** Analytical decode counts d MAC cycles
  per token step; SCALE-Sim measures the full T-column pipeline traversal
  (~130× larger). All decode numbers are analytical projections only.
- **Energy estimation is analytical** (Accelergy + CACTI at 40 nm node).
  No silicon or RTL validation.
