# Passing scores up to the VPUs in a reusable systolic MQA array

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

[Follow-up with 1–16 interleaved MACs, single-port SRAM and gate replay](INTERLEAVED_ATTENTION.md). The original smaller experiment below measures the effect of moving the scalar and vector paths independently.

**The next block can start before the previous block finishes.** In a two-head RTL simulation, the lower array accepted query 2 against the next keys at clock 1,178. The upper array was still updating query 7 against the old values until clock 1,243. Both operations used the same physical columns. One single-port value memory per column served both heads.

Across four passes over eight causal tokens, this overlap and earlier forwarding of the softmax scalars cut the transaction from **3,960 to 3,114 clocks**. That is **21.36% fewer clocks or 1.272× throughput** for back-to-back transactions at a fixed frequency. Both configurations run the same two-stage dataflow. A competitive tiled baseline at matched area and power remains an open test for this particular implementation.

[Original June report](report/report.pdf) · [Two-stage specification](report/report.tex#L164-L178) · [Integrated RTL](experimental/rtl/score_wave.v) · [40 runs](results/stationary/score_wave.csv) · [Cycle traces](results/stationary/score_events.csv)

## What travels in each direction

![Original single-head diagram with one scalar score passed upward per column](documentation/resources/mqa-designs/FinalOutVector.png)

The [multi-head drawing](documentation/resources/mqa-designs/MultiHeaded.png) replicates the row for query heads that share K and V. In the [reuse drawing](documentation/resources/mqa-designs/ReuseModel.png), the same columns cover successive blocks of keys. The report calls the upper unit the [Running Attention PE](documentation/resources/mqa-designs/AttentionPE.png). This experiment calls it the vector processing unit, or VPU.

| Path | Contents | Timing in the prototype |
|---|---|---|
| Right along each lower row | A head's query Q | Each component takes one clock per hop |
| Down each lower column | Elements of its current K | One registered hop per head, aligned to the arriving Q |
| Up from a MAC to its VPU | One scaled FP32 dot product and identifying tags | Adjacent columns deliver a query's scores one clock apart |
| Down each upper column | Four FP16 components of V at a time | The second head consumes the first head's beat one clock later |
| Right along each upper row | Running maximum m, denominator ℓ and vector numerator u | The scalars can arrive before the complete vector |
| Back to the first column | Original Q and saved state of an unfinished query | Q returns to the MAC row. The matching state returns to the first VPU |

The KV block stays assigned to the same columns for a pass. Its elements stream through the head rows. [The lower mesh](experimental/systolic-scores.md) computes each score independently. The [VPU](experimental/rtl/score_vpu.v) combines that score with its value vector and the previous column's running state. For a score s = (Q·K)/√128 it computes

~~~text
m′ = max(m, s)
a  = exp(m − m′)                  b = exp(s − m′)
ℓ′ = a ℓ + b                      u′ = a u + b V
~~~

For the first valid key, m′ = s, ℓ′ = 1 and u′ = V. A future key leaves the state unchanged. Only after the last valid key does the consumer form u/ℓ. The checker performs that final division outside the timed RTL. Each query visits each valid key once, in order. The design never writes a matrix of scores.

## What the clock trace reveals

Take query 7 in head 0 of the first SantaCoder window. In the first pass, MAC 0 delivers its score at 1,154. MAC 1 delivers at 1,155. Waiting for VPU 0 to finish all 128 components would delay VPU 1 to 1,231. Its first two inputs, m′ and ℓ′, are already ready at **1,165**. VPU 1 can calculate its own scale factors while the weighted vector is still arriving.

| Resident keys | Q7 enters MAC 0 | Scores 0 / 1 arrive | VPU 1 starts | VPU 1 finishes |
|---|---:|---:|---:|---:|
| 0, 1 | 1,024 | 1,154 / 1,155 | 1,165 | 1,242 |
| 2, 3 | 1,818 | 1,948 / 1,949 | 1,959 | 2,036 |
| 4, 5 | 2,356 | 2,486 / 2,487 | 2,497 | 2,574 |
| 6, 7 | 2,638 | 2,768 / 2,769 | 2,779 | 2,856 |

The first improvement cuts the second score's wait from 76 to 10 clocks. The early path uses eight 128-bit vector slots per head, versus 64 in the deliberately buffered control. The control uses two full rows for simplicity. This comparison gives no lower bound on storage for other implementations.

The second improvement overlaps KV replacement with the old VPU work. The old K has already crossed the MACs. Once the last V consumer has taken its first beat, each incoming K component feeds the next query directly and enters the column store for reuse. V consumption advances by four elements every two clocks while refill supplies one per clock per column. The controller packs four elements per write and gives old V reads priority on the single port. One pending write can wait for a free clock. No second KV tile is allocated.

The old computation retains its key tag while the controller moves on. In the first transition query 2 already has its saved prefix. Query 7 is still finishing in the upper row. This is why the new pass can start safely. A stalled VPU would change that argument. The integrated prototype fixes the internal cadence and checks for overwriting unread data.

## Controlled experiment

| Scalar forwarding | KV replacement after pass one | Ready, clocks | With stalls, clocks | Ready speedup |
|---|---|---:|---:|---:|
| After last vector beat | Drain then load | 3,960 | 4,520 | 1.000× |
| As soon as available | Drain then load | 3,696 | 4,254 | 1.071× |
| After last vector beat | Stream with replayed Q | 3,378 | 3,924 | 1.172× |
| As soon as available | Stream with replayed Q | **3,114** | **3,674** | **1.272×** |

The ready run saves **4 × 66 + 3 × 194 = 846 clocks**. The first term is the shorter upper drain on four passes. The second includes a 128-clock reload and 66 clocks of hidden tail work at three boundaries. The 20 query visits still occupy 2,560 lower issue clocks in every run. The optimized total is 128 initial load + 2,560 issue + 3 × 26 between blocks + 92 final drain + 256 output = 3,114. Consequently the gain depends on how often the array changes blocks. Extrapolating 21.36% to long prompts would overstate the evidence.

[The checker](experimental/rtl/check_score_wave.py) uses two isolated SantaCoder windows, positions 2,040–2,047 in heads 0 and 1, plus random, tied and late-maximum inputs. These windows attend only within the eight selected tokens. The same fixed-seed stall generator applies input gaps, output backpressure and a mid-operation reset before the timed retry. Different schedules sample different cycles of the stall pattern. The ready comparison isolates the schedule change.

- Each run issues 8 + 6 + 4 + 2 query positions for both heads. Of 80 computed scores, 72 contribute to attention and eight are masked.
- The test checks every score and all 130 FP32 words after each valid update against an ordered software reference. Every final state digest agrees across all eight runs for each input. Maximum absolute error after division versus dense FP64 attention was below 1.05 × 10⁻⁸ on the model windows and 4.02 × 10⁻⁷ overall.
- The two 32 × 64-bit V memories recorded **1,152 reads and 256 writes** per transaction. The vertical relay supplies 2,304 four-element beats to the VPUs. These counts exclude K, Q and state traffic.
- The lower mesh passed 228 separately checked score events. Independent VPU tests exercise 1, 4, 8 and 16 lanes with gaps and stalls. Yosys hierarchy and structural checks pass on the integrated top. K, Q and cross-pass state still use register arrays with multiple access paths.

## What would make the result compelling

The original report modeled **16 interleaved MACs** with one new query every eight clocks and a seven-clock upper update. This implementation has one serial dot-product context per cell, a separate scaling multiplier and a four-lane VPU. It accepts a new query every **128** clocks. The isolated VPU takes 77 clocks from score acceptance to completion and accepts a new score on the following clock. Moving the scalars earlier reduces the delay between neighboring columns. It does not give one VPU the ability to accept a new query every 11 clocks.

This distinction yields a practical next test. Two MAC contexts staggered by 64 clocks would already outrun one four-lane VPU at steady state. Measure a wider or pipelined VPU alongside the second context, account for all extra Q/K bandwidth, and record the score queue depth and backpressure. Compare with the same number of multipliers, SRAM ports and clock budget in a cached tiled engine. An advantage must survive both the arithmetic and the state movement.

The [prior-work review](experimental/stationary-context.md) identifies precedents for KV-outer loops, spatial online softmax and restoring partial state. The defensible research question is narrower. How much of the next block can a shared-head array admit while the previous block still owns some of the same physical storage? This feasibility result warrants testing. Priority and equal-power efficiency remain unproven.

## Related results with different hardware

The [one-head feedback controller](experimental/carry-loop.md) shares arithmetic between dot products and value updates. It has a separate SRAM implementation with 26 macros. Its [refill experiment](results/stationary/refill.csv) took 3,016 clocks with serialized loading, 2,827 with in-place overwrites and 2,482 when the first column began the next pass early. The [paired cached tile](results/asic/rtl_many.csv) took 2,818. The latter comparison saves 11.92% of clocks while using [2.11% more mapped area](results/stationary/loop_area.csv). The [physical results](experimental/native-results.md) cover that family and other comparison designs. None of those layouts implement the split MAC/VPU array above.

The [ideal slot sweep](results/stationary/overlap.csv) over 28,185 Azure lengths estimates 12.67% fewer array slots at 329 four-lane columns and 9.38% fewer at 196 eight-lane columns for the shared-arithmetic schedule. It excludes refill service, scratch and external stalls. At 32 heads only 337 unfinished positions fit in 8 MiB when storing both Q and FP32 state. The [capacity experiment](experimental/stationary-capacity.md) quantifies the trade between reloading KV and spilling state. The [alternating direct-read study](CLUSTERED_ATTENTION.md) uses another dataflow entirely.

## Reproduce

Use Python, NumPy and Icarus Verilog at the repository root. Prepare the [activation fixtures](experimental/activations.md) for model-window results. The checker explicitly labels synthetic-only runs when the fixtures are unavailable. The Windows portable build accepts the additional argument `--windows-library ../mqa-systolic-review/iverilog/Library`.

~~~powershell
python -B experimental/rtl/check_systolic_scores.py
python -B experimental/rtl/check_score_vpu.py
python -B experimental/rtl/check_score_wave.py
python -B experimental/rtl/check_stationary_refill.py
python -B analysis/stationary_overlap.py
python -B analysis/check_stationary_overlap.py
python -B analysis/check_stationary_capacity.py
~~~
