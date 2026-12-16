# Adaptive prefill under memory constraints

Local experiments on the MQA_Systolic checkout based on ddf5b18, 15 December 2026. All performance numbers are modeled cycles. Yosys results cover control logic only.

**Which decision matters?** On a fixed machine, changing policy with prompt length saved 0.14% in aggregate over the best fixed policy per profile. When the same machine alternated between two memory service rates, the first required KV load was useful for policy choice. The saving was 8.97% against a baseline allowed to know the best policy for every prompt length in hindsight. The two rates and memory model are synthetic. The relevant paper question is whether a short observation predicts bandwidth over the remaining job.

## Results on a fixed machine

The [deployment sweep](../analysis/experiment_deployment.py) uses 32 heads, dimension 128, 512 columns, 8 MiB of carry storage and ten prompt lengths from 257 to 6,144. It crosses 2, 8 or 16 serial MACs per PE with 16 or 128 SRAM banks. Each of the six machines sees each prompt once at 128 and once at 512 B/cycle. Within a job bandwidth stays constant. All policies pay for the same input, output and KV representation. Each adaptive job pays four additional setup cycles.

| Comparison across the same 120 jobs | Baseline cycles | Adaptive cycles | Reduction |
|---|---:|---:|---:|
| Best policy for each machine and bandwidth, fixed across lengths | 129,537,684 | 129,360,201 | 0.14% |
| Best policy for each machine, fixed across lengths and bandwidths | 142,991,768 | 129,360,201 | 9.53% |
| Best policy for each machine and length, fixed across bandwidths | 142,108,992 | 129,360,201 | 8.97% |
| Fastest of all three for each individual job | 129,336,798 | 129,360,201 | −0.018% |

These are ratios of sums, so long jobs carry more weight. The first three baselines are selected in hindsight. Each fixed-machine and fixed-bandwidth gain was below 0.41%. With both bandwidths pooled, the 2-MAC, 16-bank machine saw 1.179× over its best fixed policy. The 16-MAC, 128-bank machine already favored hybrid and lost 57 cycles across 20 jobs. In that last machine, the two policies selected for some small jobs had equal execution cost or nearly so.

[Fixed profiles](../results/adaptive/fixed_profiles.csv) · [Mixed profiles](../results/adaptive/mixed_profiles.csv) · [Per-job costs](../results/adaptive/deployment.csv)

## Can the first transfer distinguish the rates?

Every policy needs the first KV tile. The [probe experiment](../analysis/experiment_probe.py) times that one cold load, compares it to the midpoint of the two configured service costs and picks the corresponding cost triple. For 512 columns the load is 262,144 bytes. With four 64 KiB row opens and a 40-cycle response, the expected observations are 648 and 2,184 cycles. The threshold is 1,416 cycles. A shorter first tile gets its own threshold. The RTL receives the elapsed count as an input. The controller below assumes the first tile stays resident and its first emitted descriptor reuses it.

| Extra delay on the probe, uniform integer cycles | Wrong rate | Saving vs length-aware policy |
|---|---:|---:|
| 0 | 0 / 120 | 8.97% |
| 0–512 | 84 / 7,680 | 8.97% |
| 0–1,024 | 1,101 / 7,680 | 6.57% |
| 0–2,048 | 2,454 / 7,680 | 3.21% |

Each noisy row uses 64 draws per job with seed 8634. Each policy pays the same extra delay. The experiment reuses the per-policy cycle counts because the next operations start after the cold transfer. Correct classification is expected in the clean case by construction. A bad classification can still pick the right policy. If the two bandwidth labels are always swapped the adaptive total rises to 199,914,944 cycles. The simple 50/50 mixture and one-sided noise do not model arbitrary interference during a job. The test needs traces from a shared memory controller.

[Probe observations and noise trials](../results/adaptive/probes.csv) · [Issued tiles](../results/adaptive/probe_commands.csv)

## What the scheduler actually does

The [host model](../analysis/adaptive_prefill.py) evaluates three whole-job schedules from geometry and memory parameters before simulating any of them. It approximates each tile's fill and streaming costs, adjusts row locality for alternating transfers and adds KV service and launch overhead. It never consults measured policy cycle counts in the decision. A lower ID wins ties. The host can precompute the two triples for a known shape. Host execution, table storage, loading configuration registers and collecting the counter are unpriced. Setup latency assumes all fields are already available.

| ID | Policy | Storage and traffic rule |
|---|---|---|
| 0 | Spill | Keep the longest-lived suffix of query states. Write excess state to DRAM, then reread it at the next pass. |
| 1 | Group | Process only as many surviving queries as fit. Reload each group's causal KV prefix and reread Q on each pass. |
| 2 | Hybrid | Keep Q with each local state. This shrinks groups but removes Q rereads. The primary layout rewrites the whole record. |

The first group also includes queries that finish in tile zero without any stored state. Remaining groups restart at key zero. Each command gives a half-open query interval, a half-open KV interval and the first query mapped to local SRAM. The last tile can include masked positions. The deployment sweep separately tests a split layout which writes Q only once. This fourth sensitivity column is excluded from the three-policy oracle.

**Model boundaries**

* FP16 Q/K/V and output, FP32 maximum, denominator and 128 numerator elements. A query record across H heads uses 520H bytes, or 776H with Q. The carry budget excludes KV storage, per-PE registers, wires and staging. Each side has a finite block FIFO and one launch or assembly register. Provisioning for the largest record on both sides takes up to 2 × (FIFO depth + 1) × block size × 776H bytes beyond the carry budget.
* [Single-port SRAM](../analysis/carry_banks.py) stripes 16-byte lines over banks with FIFO issue per bank. Read and write traffic competes. Summed request wait can overlap. [DRAM](dram.md) rounds to 64-byte bursts, serializes row changes and charges 24 cycles per open, eight per direction change and 40 response cycles by default. The scheduler overrides the standalone model's row size to 64 KiB for the reference case. A single logical open row approximates an aggregate link. Physical bank parallelism, refresh, scheduling and calibration to a specific device remain open.
* The event model preloads each tile and charges 14 cycles per command. It issues four-query DMA blocks with two slots per FIFO by default. Completion credits retire in order. When the output queue fills, the wavefront freezes. The issue interval is max(ceil(128 / MACs), upper stage cycles), with seven upper cycles by default. Fill takes 128 + (tile width + H − 1) × interval. This inherits the analytical array pipeline, including ideal internal forwarding and multicast. Timing closure, floating-point pipeline behavior, actual array feasibility and total silicon cost remain unknown.

## Revisiting the original claim

At 8,192 tokens, 2,048 columns, 64 heads, 32 MiB of state, 64 banks and 512 B/cycle, the old idealized 2.11× advantage of grouping at 16 MACs falls to **1.76×** over spilling. At four MACs the finite-memory model changes the winner. These are schedule comparisons within the same projected array. They establish no speedup over an optimized GPU or a different accelerator.

| MACs per PE | Spill | Group | Hybrid | Selected |
|---:|---:|---:|---:|---|
| 1 | 3,896,586 | 8,628,298 | 11,085,706 | Spill |
| 2 | 3,099,278 | 4,361,458 | 5,598,578 | Spill |
| 4 | 2,893,652 | 2,404,450 | 3,205,727 | Group |
| 8 | 2,793,860 | 1,718,088 | 2,185,275 | Group |
| 16 | 2,758,444 | 1,563,376 | 1,854,704 | Group |

At 16 MACs, cutting to 16 banks changes the winner to spill. Raising it to 128 banks favors hybrid. This is why the pooled result across different machines needs a fixed-machine control.

## Generalization and failure cases

The initial estimator missed short alternating memory streams. Accounting for row reopenings improved development accuracy from 184 to 204 of 216. The revised estimator was then evaluated on 240 seeded samples from six new shapes, with 239 unique configurations. It chose a fastest policy in 197 of 240 and consumed 462,960,354 cycles versus 514,456,323 for always grouping and 457,168,364 for per-job hindsight. Mean excess cycles were 2.00% per sample, p95 was 13.07%, and the aggregate excess was 1.27%.

The worst miss was case 284 at 769 tokens, eight heads, two-query blocks, one FIFO slot and a 120-cycle response. Estimated group and hybrid costs were 55,547 and 55,683. The event simulation took 220,791 and 140,984 cycles respectively. The chosen schedule plus setup lost 56.61%. The estimator understates exposed latency in shallow queues. The correction should be evaluated on a new holdout.

[Decisions](../results/adaptive/decisions.csv) · [Traffic, stalls and utilization counters](../results/adaptive/counters.csv) · [Spill](../results/adaptive/spill_trace.csv), [group](../results/adaptive/group_trace.csv) and [hybrid](../results/adaptive/hybrid_trace.csv) request traces

## Implementation checks

* 23 Python regression tests passed. Independent checks covered 4,000 SRAM requests and 10,000 DRAM requests. Replaying the actual address streams for 385 queries and one representative head gave a maximum absolute error of 3.10 × 10⁻⁷ or less against dense FP64 attention for every policy.
* The [selector](rtl/selector.md) replayed all 497 decisions. The [sequencer](rtl/prefill_sequencer.v) matched 8,297 emitted commands including backpressure. The [integrated RTL](rtl/adaptive_prefill.v) independently consumed both cost triples and the clean probe value for 120 jobs and matched 2,482 commands with four setup cycles per job.
* [Yosys 0.71 synthesis](../results/adaptive/integrated-yosys.log) of the flattened controller reported 4,564 generic cells including 586 flip-flops, zero structural issues and a longest topological path of 46 logic levels ending at the query upper bound. This is a generic logic count. Area, clock, power, SRAM, DMA, measurement counter and the attention arithmetic are outside the synthesis result. The Python Wasmtime backend failed on ARM64. Node WASI ran the same YoWASP Yosys module successfully.

## Reproduce

Use Python 3.10+, NumPy, Icarus Verilog with SystemVerilog support and Yosys. Run from the repository root. Outputs are regenerated in the Git-ignored results/adaptive directory. For the local Windows Icarus distribution, append `--windows-library ..\mqa-systolic-review\iverilog\Library` to the three Icarus commands to use its standalone compiler stages.

```powershell
python -B -m unittest discover -s analysis -p "check_*.py"
python -B analysis/experiment_adaptive.py
python -B analysis/experiment_deployment.py
python -B analysis/compare_adaptive.py
python -B analysis/experiment_probe.py
python -B experimental/rtl/check_selector.py --replay results/adaptive/decisions.csv
python -B experimental/rtl/check_sequencer.py
python -B experimental/rtl/check_prefill.py
Set-Location experimental/rtl
yosys -p "read_verilog adaptive_select.v prefill_sequencer.v adaptive_prefill.v; synth -top adaptive_prefill -flatten -noabc; check -assert; stat; ltp -noff"
```

The highest-value next test is to replay measured, time-varying bandwidth on a fixed design. Include a static per-length lookup, a policy using recent bandwidth history, an optimized query-resident implementation and setup costs. Measure whether the first tile predicts service over the rest of the job. The static-bandwidth result alone offers little justification for extra logic.
