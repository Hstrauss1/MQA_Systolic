# Query-resident causal attention in RTL

The strongest measured broadcast comparison here is **rolling retirement**. For eight tokens, four query columns, one head and four lanes, the paired schedule reduces elapsed clocks from 1,863 to 1,667. It needs six more 32×64 single-port macros in the SRAM version. This is a small fixed-length simulation with prompt data ready at the interface. Clock rate, physical area and the system cost of reordering the second tile determine whether the difference translates to useful throughput.

## Reproduce

From the repository root with Python, NumPy and Icarus installed, run these commands in order.

```powershell
python -B experimental/rtl/check_cached.py
python -B experimental/rtl/check_cached_pair.py
```

For the separate Windows 13 tool bundle, append `--windows-library ../mqa-systolic-review/iverilog/Library` to both commands. A subset such as `--design b4` checks the selected hardware without replacing the output tables. The full second run also checks against the first run's CSV. Simulation uses [sram_model.sv](rtl/sram_model.sv), which drives unknown data after inactive or write cycles and models a synchronous read. It enables the port-collision assertions in the RTL. For synthesis use the black box in [sram_blackbox.v](rtl/sram_blackbox.v) and the arithmetic sources `fp32_math.v`, `fp32_exp.v`, `fp32_exp_pipe.v`, `attention_pe.v`, shared [cached_pe.v](rtl/cached_pe.v) and [cached_store.v](rtl/cached_store.v), and one top from the table.

| Top | Supported length | Scheduling |
|---|---|---|
| [cached_array](rtl/cached_array.v) | Runtime `1 ≤ n_tokens ≤ N` | Consecutive ascending tiles, barrier between load, scan and emit |
| [cached_roll](rtl/cached_roll.v) | Fixed `n_tokens = N = 2C`, C ≥ 2 | Two ascending broadcasts, retire one position after each completed diagonal |
| [cached_pair](rtl/cached_pair.v) | Fixed `n_tokens = N = 2C`, C ≥ 2 | Ascending broadcast then descending queries with neighbor-forwarded K and V |

## Interface and storage

- W is the number of FP16 lanes per PE, either 4 or 8. C counts resident query positions. H heads each have C arithmetic PEs. D is fixed at 128. N sets cache capacity in tokens and fits a 16-bit positive count. F is the number of FP16 K and V pairs accepted per cycle, a power of two between W and 64. A 32-head test exercises the barrier design with C = 1.
- A rising edge with `start_valid && start_ready` accepts `n_tokens`. Invalid lengths are refused. KV then arrives once in ascending token order, `128/F` beats each. Every input and output stream uses valid/ready. Q arrives in `128/W` beats per token carrying all heads. Within a beat, lane zero of head zero is least significant. On the two-tile tops `q_index` identifies the requested token when `q_ready` is asserted. Both Q and outputs are ascending in the broadcast designs. The pair uses 0 through C−1 then 2C−1 down through C. No external reorder buffer is included.
- Each output row has a header (`out_meta`, FP32 maximum and denominator per head) and 32 beats of four FP32 numerator elements per head, with `out_last` on beat 32. `out_index` tags the row, and `done` pulses after the final row handshake. A downstream consumer divides the numerator by the denominator. Synchronous reset aborts the current command. Subsequent commands overwrite all data they use, including after a partial fill or stalled output.
- [cached_pe](rtl/cached_pe.v) holds the query and numerator in three 1RW macros at W4 and four at W8. W8 uses upper addresses in two banks for Q, then all four low halves for numerator data. The running maximum and denominator live in registers. The first key starts a fresh state. Subsequent updates alternate numerator reads and writes. A stalled output retries its SRAM read. Each active head consumes exactly keys 0 through its own query index in order.
- The baseline scratch cost is `(F/2) × ceil(N × (128/F) / 32)` macros for both K and V plus local state. Each array uses independent depth groups, enabled only on access. Wide fills use line staging and a registered W-wide broadcast. The paired scratch instead divides tokens by bit 1 of the token index. The same formula applies separately to the two groups, including rounding. In the measured cases `F = W` for both two-tile designs and scratch macro counts match. No design implements a backing-store miss path.

## What changes between schedules

In [runs.csv](../results/cached/runs.csv), the barrier design uses a short first tile of `(n−1) mod C + 1` positions, then full tiles. A tile scans all keys up through its highest query. Masked columns stay in lockstep with updates disabled. Let `B = 128/W`, `L = 128/F`, and `I = 15 + W + 3B`. Each key takes 115 clocks at W4 or 71 at W8. The first K word costs a prime cycle per tile. For later keys the previous done edge requests that word. The testbench checks the elapsed clocks from the accepted command edge to final acceptance against the following count.

```text
barrier  = nL + nB + ceil(n/C) + I × sum(n, n−C, ... positive terms) + 33n
rolling  = nL + CB + 1 + 3C × I + (33+B) + 33
paired   = nL + CB + 1 + (2C+2) × I + 33C
```

Rolling and paired counts assume two full tiles. All three equations assume no stalls. Rolling retires column j during the next slot while other columns compute. A turnover sends 33 output beats then loads a replacement query in B beats. This fits inside one slot at both widths. The last column of the first tile still needs its own turnover, with the final Q beat priming K0. The last query of the second tile needs only 33 clocks to drain. Concurrent input and output beats on the same column are outside these designs.

In the pair, slot t delivers key t to original query j when t ≤ j. Slot j+1 turns column j over. Slot j+2 starts query `2C−1−j` on key zero. Thereafter it receives key `t−j−2`, so all descending queries finish in slot `2C+1`. For instance, C = 4 at slot 3 has columns computing Q7/K1, Q6/K0, turning over Q2 to Q5, and computing Q3/K3. The last C rows drain serially. The paired slot count is smaller by C−2, with a larger final drain than rolling.

When the prefix needs key t while column zero needs key t−2, bit 1 is always opposite. Each cache group thus supplies at most one token. Removing that bit compacts the address within the group. This proof applies to the first pair only. Later pairs with a nonzero starting offset generally require a different conflict solution.

The pair offers two relay implementations. The default has 4,096 register bits between adjacent columns. With `RELAY_SRAM=1`, parity stripes hold even and odd beats of K and V. Write the consumed beat while reading the next beat from the opposite stripe. The last K write is odd, freeing the even stripe for the first V read. A return register holds V over the intervening clock. Each link costs two macros at W4 or four at W8. These links are shared by all heads.

## Measured clocks and numerical checks

The tables use rising edges in Icarus RTL simulation with the same arithmetic, prompts, external beat widths and query count within each row. The [two-tile CSV](../results/cached/paired.csv) reports both relay implementations and rolling using the same checker. All rows below are unstalled.

| Case | W/H/C/N/F | Barrier | Rolling | Pair | Pair clocks saved vs rolling | Macros rolling / SRAM pair |
|---|---|---:|---:|---:|---:|---:|
| b4 | 4/1/4/8/4 | 2,158 | 1,863 | 1,667 | 10.52% | 28 / 34 |
| b8 | 8/1/4/8/8 | 1,374 | 1,127 | 1,035 | 8.16% | 32 / 44 |
| p4 | 4/2/3/6/4 | 1,619 | 1,422 | 1,308 | 8.02% | 30 / 34 |
| p8 | 8/2/3/6/8 | 1,031 | 866 | 812 | 6.24% | 36 / 44 |

At b4, rolling alone recovers 295 of the 491 clocks saved relative to the barrier. The remaining 196 come from saving two 115-clock slots and spending 34 more clocks on turnover and drain. The paired clock frequency must exceed 89.48% of rolling's frequency for the b4 cycle advantage to survive. Relative clock and area costs matter especially at p8 where the margin is only 54 clocks. A further baseline could overlap Q loading with output on independent banks or buffer extra Q rows. These are open optimization opportunities.

- The barrier checker completed 104 commands across 12 configurations, checking 108,420 raw FP32 words and 2,842 active head-key evaluations, with 36 additional mid-command resets. It also compared [13,000 final words](../results/cached/linked_states.csv) across ten cases bit-for-bit with the connected linked RTL. Linked intermediate transfers are excluded from that comparison. The barrier tolerates arbitrary legal runtime tails, including n = 1 and a cache smaller than 32 tokens.
- The two-tile checker tests 60 commands and 36 additional resets across rolling, FF relays and SRAM relays. The 78,000 raw state words are compared to the FP32 model. For matched prompts, the checker compares row-sorted payload digests across modes and against available barrier outputs. Random inputs use seed 212+n. Tied logits and a late dominant key exercise maximum updates. The FF and SRAM variants must also agree on clocks under identical stalls.
- Across both runs, every state word matched the independent [ordered FP32 model](rtl/check_long_accuracy.py). A second dense FP64 computation uses direct matrix products, maximum subtraction and exponentiation over all valid keys per query. Worst absolute discrepancy was 1.55×10⁻⁶ for raw state and 4.03×10⁻⁷ or less after division. The test tolerances are 3×10⁻⁵ absolute plus 2×10⁻⁵ relative for raw values, and 5×10⁻⁶ absolute plus 10⁻⁵ relative after normalization. These finite test vectors do not establish a bound on arbitrary inputs.
- The benches check every arithmetic slot, per-column key and value beat, mask or launch, ordering and held output payload. The stall code 1 injects deterministic valid/ready gaps. Code 2 also blocks a turnover output for more than one slot. The datapath finishes an in-flight key, then waits for outstanding IO before priming the next key. The measured `turnover_extension` counts these extra clocks. For instance b4 SRAM with random data and stall code 2 took 2,011 clocks with 117 clocks of extension. Raw Q and output wait counts can overlap compute. To recover total latency from the unstalled equation, add `kv_wait`, `outside_q_or_out_wait` and `turnover_extension` only.

## Scope for a paper

This experiment validates cache traffic, sequencing, arithmetic and turnover on the stated configurations. It excludes DMA startup and burst service, host reordering, a normalized output datapath, clock distribution and physical wire delay. Small-array throughput cannot establish the behavior of hundreds of columns or the variable-length multi-pair schedule in [gap_wave.py](../analysis/gap_wave.py). That model prices separate streams, windows, startup and backing-memory service. The two-tile hardware uses direct banked access and a single prime. Applying the measured percentage to long contexts would bypass those differences.
