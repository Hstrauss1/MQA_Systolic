# Multi-tile rolling and paired causal attention

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The [fixed two-tile experiment](cached.md) now has two variable-length implementations. [cached_many.v](rtl/cached_many.v) pairs consecutive tiles and [cached_many_roll.v](rtl/cached_many_roll.v) supplies the matched rolling broadcast. Both accept 1 to N runtime tokens with 2 ≤ C, 2C ≤ N ≤ 65,535. They reuse the original arithmetic and synchronous 1RW SRAM contract. Existing two-tile tops are unchanged.

**Result.** With four columns, one head and four lanes, pairing saved 295 clocks at 16 tokens and cost 50 extra clocks at 13 tokens. The two schedules tied at 12. The number of active head-key evaluations is identical. The sign of the gain depends on tile alignment as well as on the cost of draining or replacing queries.

## How the bank conflict is eliminated

Number tokens from zero. A pair begins at query offset `a`, with an ascending tile of width `s` and a full descending tile of C queries. In slot `t`, the prefix broadcasts key `t` when `t < a+s`. The descending wave enters column zero at slot `a+2` with key zero, then advances one key per slot. Neighbor links delay key and value data by one entire slot per column. Without additional staging the two concurrent requests would be separated by `a+2`, which can be even or odd across prompts.

Store K and V once, striped by **token parity** with local index `floor(token/2)`. When `a` is odd, inject the wave directly. When `a` is even, read each wave token one slot early through an extra [cached_relay](rtl/cached_pair.v). This shifts its physical request time without changing the arithmetic slot. The difference between the two cache addresses is then `a+2` for odd a and `a+1` for even a. Both are odd. Two simultaneous requests always reach different parity groups. At the end of a staged wave the relay supplies the last token without an extra cache read.

The additional relay costs two 32×64 macros at W4 or four at W8 shared across heads. With C−1 neighbor relays the total is `C × W/2` relay macros. No full K or V replica is needed. Each parity group rounds depth independently, which can add padding. The prefix accounting and pair accounting both include SRAM fill. No extra compute slots are needed for bank service. The longer data path and new selection logic still need physical timing assessment.

## Ordering and cycle accounting

All inputs use the [cached interface](cached.md). The first ascending tile has width `(n−1) mod C + 1`, all later tiles have width C. If the tile count is odd, the paired design first runs one ascending tile alone. Within each remaining pair, column j computes query a+j when j<s, retires it at slot a+j+1 and takes query `a+s+C−1−j`. Columns j≥s preload their descending query during the initial load. In a one-query leading pair, a masked column supplies timing for the turnover-only slot. It commits no arithmetic result. The two-tile order generalizes to one ascending and then one descending output group per pair. The `q_index` tag is important because a partial pair may need preloads before the other descending rows.

The rolling baseline starts with `min(n,C)` consecutive queries. Query i owns position `i mod C`. It retires in the slot after key i and, if available, loads query i+C. Thus even a short first tile uses otherwise free positions. The last position to retire at a tile boundary must finish its output and any replacement load before the next tile starts. Its last Q beat primes K0, leaving just one explicit prime for the entire command.

Let `B=128/W`, `L=128/F`, `I=15+W+3B`, `g=ceil(n/C)`, and let `S` be the sum of ascending tile endpoints, i.e. n, n−C, n−2C and so on down to the last positive term. For a pair beginning with width s, the reduction in slots is s−2. Hence a one-query opening tile adds one slot. Each pair loads C queries outside its compute window and drains C complete rows afterwards. An unpaired singleton of width s loads and drains s rows. Let M be that total number of rows outside compute, and P the count of pairs plus any singleton.

```text
rolling = nL + (min(n,C)+g−1) B + 1 + S I + 33g
paired  = nL + M(B+33) + P + [S − sum(s−2 across pairs)] I
```

The expressions count cycles after the accepted command edge through final acceptance without stalls. The rolling boundary assumes serialized output and query replacement, as does pairing. A paired group boundary here fully drains the previous group and then loads the next. External stalls extend the count by `kv_wait + outside_q_or_out_wait + turnover_extension`. A busy turnover can delay the next launch. The CSV's individual Q and output waits can overlap compute, so adding them together would overcharge stalls.

## Matched RTL results

Rows below come from the [main run](../results/cached/many.csv) and the [short-tile run](../results/cached/many_tails.csv) with no stalls. A negative saving means rolling finished first. In each comparison both schedules used the same arithmetic width, prompt, number of columns, heads, cache capacity and fill port. Clock frequency and chip area are separate questions.

| W / H / C / N / F | Runtime n | Rolling clocks | Paired clocks | Paired saving |
|---|---:|---:|---:|---:|
| 4 / 1 / 4 / 16 / 4 | 8 | 1,863 | 1,667 | 10.52% |
| 4 / 1 / 4 / 16 / 4 | 12 | 3,436 | 3,436 | 0.00% |
| 4 / 1 / 4 / 16 / 4 | 13 | 3,993 | 4,043 | −1.25% |
| 4 / 1 / 4 / 16 / 4 | 14 | 4,485 | 4,420 | 1.45% |
| 4 / 1 / 4 / 16 / 4 | 16 | 5,469 | 5,174 | 5.39% |
| 8 / 1 / 3 / 13 / 8 | 10 | 1,951 | 2,018 | −3.43% |
| 8 / 1 / 3 / 13 / 8 | 12 | 2,551 | 2,476 | 2.94% |
| 4 / 2 / 3 / 12 / 16 | 10 | 2,935 | 3,002 | −2.28% |
| 4 / 2 / 3 / 12 / 16 | 12 | 3,871 | 3,708 | 4.21% |

At n=16 the first design reduces 40 slots to 36, worth 460 clocks at I=115. Group boundaries consume 165 extra clocks, leaving 295 saved. Its rolling design uses 32 KV plus 12 local macros. Pairing adds eight for relays. At n=13, widths 1,4,4,4 reduce 28 slots to 27, worth only 115 clocks against the same extra 165. A controller that chooses a schedule by prompt length could avoid some losses, but the present comparison uses two distinct hardware tops.

## Reproduction and limits

```powershell
python -B experimental/rtl/check_cached_many_schedule.py
python -B experimental/rtl/check_cached_many.py
python -B experimental/rtl/check_cached_many.py --tails
```

Append `--windows-library ../mqa-systolic-review/iverilog/Library` to the last two commands for the separate Icarus 13 Windows bundle. The first script checks 1,230 control cases at C=2 through 16 and n=1 through 82 in software. Its 234,489 slots include 17,024 simultaneous bank reads, 72,587 staged and 62,951 bypassed wave keys. It checks relay propagation, addresses, all query permutations and slot totals.

The [testbench](rtl/tb_cached_many.sv) receives expected per-column key indices from an independent schedule of individual query prefixes. It checks every active K and V beat, mask, output order, hold protocol, reset response and cycle accounting. Repeated commands use uncleared SRAM. The [Python checker](rtl/check_cached_many.py) verifies the raw FP32 state against the ordered model and compares numerically with dense FP64 attention. It also checks matching row-sorted output digests across the two tops.

Across 50 completed RTL commands, 77,220 FP32 state words matched bit for bit, with a maximum normalized absolute discrepancy of 4.51×10⁻⁷ against the dense reference. The bench exercised 18 additional command aborts and 52 slots with simultaneous KV requests. Stalled runs test correctness and overrun handling. Different schedules encounter different portions of the pseudorandom backpressure trace, so the performance comparison above uses only unstalled commands.

This hardware has no DMA, external reorder memory, post-normalization unit or cross-group prefetch. A single prompt fills the cache and runs to completion. The formulas account for its specific IO protocol. The bank-conflict result does not validate the external memory timing or area assumptions of a much larger system.
