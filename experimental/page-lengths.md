# Full KV page execution with eight live queries

> Historical experiment, **not the target architecture**. See the [design report](../report/report.tex) for the shared-head KV-stationary array.

The [overlapped array](rtl/paged_overlap.v) advances **one 8×8 off-diagonal block every 1,024 clocks** once it starts issuing. Waiting for the complete pipeline drain and the next fill costs 1,432 clocks per block in the [simpler array](rtl/paged_wave.v). Both produce identical states on the tested inputs and use the same 40 single-port SRAMs. The [expanded two-column cached engine](rtl/expanded_cache.v) keeps eight query states in 40 SRAMs and advances every 3,680 clocks. All three transfer the same payload. A fixed clock comparison alone cannot establish a win under a power limit.

[Command results](../results/stationary/paged_overlap.csv) · [Drain and refill](../results/stationary/paged_wave.csv) · [Expanded cache](../results/stationary/expanded_cache.csv) · [Trace aggregates](../results/stationary/page_lengths.csv) · [Independent checks](../analysis/check_page_lengths.py)

## The command under test

A command computes the **last eight query rows** of a causal prefix. For 24 KV positions this means queries 16–23. The host sends KV rows 0–7 first, then the eight Q rows, then KV rows 8–15 and 16–23. The first two pages each contribute 64 updates. The final diagonal contributes 36. The tile returns eight sets of maximum, denominator and 128 FP32 numerator words. Each command therefore evaluates one head of one layer for a group of queries. A complete 24-token prefill takes three commands, with one, two and three KV pages respectively.

The lower serial MACs pass scores to the shared upper unit. The upper unit initializes each query once, on its very first key. Local key zero on a later page restores the previous numerator and statistics. Only the diagonal page masks a second key. All earlier pages visit all eight rows for every key pair. While a new page starts below, the prior page can still be updating vectors above. The upper diagonal flag changes on arrival of the new page's first score. At that instant the preceding Q7 update is unmasked and the preceding Q6 score is at least 64 clocks old.

| One command, ready ports | Drain and refill | Overlapped | Expanded cache |
|---|---:|---:|---:|
| 8 KV rows | 1,408 | 1,408 | 2,687 |
| 16 | 2,840 | 2,432 | 6,367 |
| 24 | 4,272 | 3,456 | 10,047 |
| 32 | 5,704 | 4,480 | 13,727 |
| 64 | 11,432 | 8,576 | 28,447 |
| 128 | 22,888 | 16,768 | 57,887 |
| First accepted KV beats for 24 rows | 0, 1464, 2896 | 0, 697, 1721 | 0, 3196, 6876 |
| 64-bit SRAM reads for 24 rows | 18,688 | 18,688 | 21,120 |
| 64-bit SRAM writes for 24 rows | 7,168 | 7,168 | 12,288 |

Cycles in this table start with KV fill and end on the last accepted output beat. They omit one start handshake. Each design ran 21 shared tests, with two activation windows covering all six lengths and additional trials for stalls, ties, random data and a late maximum. The [striped checker](rtl/check_paged_wave.py) compares each score and every stored scalar and vector word after each pair to serial FP32 software. The [cached checker](rtl/check_expanded_cache.py) checks each active key against four-lane accumulation. The accumulation orders differ. Both compare normalized output with a dense FP64 reference. The three-page striped run checks 168 scores and 10,920 intermediate state words.

## Complete 24-position prefill

The [sequence bench](rtl/tb_page_sequence.sv) sends three consecutive commands without resetting the tile. This tests whether state from a completed group leaks into the next one. The [checker](rtl/check_page_sequence.py) verifies all 3,120 returned FP32 words against the appropriate summation order. It also divides each numerator by its denominator and compares with dense FP64. The maximum absolute normalized error for the two real activation windows was below 2.2 × 10⁻⁸.

| Engine | Start clocks from first command | All clocks | Rate vs expanded |
|---|---|---:|---:|
| Expanded cache | 0, 2688, 9056 | 19,104 | 1.000× |
| Drain and refill | 0, 1409, 4250 | 8,523 | 2.241× |
| Overlapped | 0, 1409, 3842 | 7,299 | 2.617× |

These counts include command starts. Each simulation sends 48 KV rows, 24 Q rows and returns 24 output rows. The input-only reuse traces begin with three reset clocks, then the first command. The command boundaries and tensor hashes are recorded for [overlap](../results/asic/paged_overlap_prefill_reference.csv), [drain and refill](../results/asic/paged_wave_prefill_reference.csv) and [cached](../results/asic/expanded_cache_prefill_reference.csv). The final group reproduces the standalone three-page result byte for byte. A separate 19-position test appends five zero rows. The stress variant aborts a partial command during KV replacement, resets the controller, then runs all three groups with random input and output pauses. Each design reproduces its unstalled digest for all 19 valid positions. See the [12 sequence tests](../results/stationary/page_sequence.csv).

## Why refill overlaps safely

1. Each off-diagonal page contains four key pairs times eight queries. New visits start every 32 clocks. Q7's final numerator commit releases its key pair 184 clocks after that pair's last launch.
2. The incoming key and value words advance together. A released V pair has no readers. Its striped K banks may still serve a different pair, so the controller withholds the beat on any cycle that reads the destination bank. A completed pair becomes eligible only after its last word arrives. If the pair is late, the dependent launch waits for the next 32-clock boundary.
3. The [independent event model](../analysis/check_page_lengths.py) places every read and write on a physical bank, row and clock for both wave schedules. It rejects two accesses to one bank in a clock, and records which logical operand each read should see, including carry writes and reads. At the tested no-stall lengths the tightest margin between a completed refill and its next launch is **402 clocks**. This is a schedule margin under continuous service. It does not bound arbitrary stalls.
4. The expanded control starts its first pair after two Q rows and a one-clock prime. Each 115-clock key step handles two queries. The last pair releases each key for refill when it finishes that step. Completed diagonal pairs can retire during later pairs. The final two outputs require 66 clocks.

## The 28,185-request projection

The [source and checksums](stripe-trace.md#full-trace-results) identify the Azure code and conversation traces. The [aggregate CSV](../results/stationary/page_lengths.csv) weights every observed context length by request count. It applies the RTL schedule recurrence to 4,119 lengths with ready ports. The activation tests above are separate from the length projection. Arrival times, generated tokens, memory contention, final division and the rest of the model are outside these times.

For a prompt of length n, append zeros up to the next group of eight. Discard padded output rows. Causal masking prevents padded keys from affecting earlier real queries. Let g = ceil(n/8) and e = g(g−1)/2. Execute g consecutive commands. They contain g diagonal pages and e off-diagonal pages. Including one start handshake per command gives the following totals.

| Controller | Formula | All clocks | Rate vs expanded at equal clock |
|---|---|---:|---:|
| Expanded cache | 2,688g + 3,680e | 3,490,537,814,240 | 1.000× |
| Drain and refill | 1,409g + 1,432e | 1,360,113,236,635 | 2.566× |
| Overlapped | 1,409g + 1,024e | 974,628,331,075 | 3.581× |

The trace requires 5,065,155 commands and 944,815,945 off-diagonal pages. Padding adds 99,396 tokens to 40,421,844 real tokens. The schedules execute 60,650,566,060 updates including padding versus 60,505,671,906 useful updates. All three move **3,922,157,467,840 payload bytes** at the interface, counting 512 bytes per KV row and 776 bytes per query and result combined. This does not specify which memory level supplied the data.

With one copy per design and a single sustained frequency, the overlapped wave breaks even at **27.922% of the expanded cache clock** for the combined trace. For an isolated 24-key command the threshold is 3,456/10,047 or 34.4%. For a prompt of eight tokens or fewer it is 1,409/2,688 or 52.4% including start. These differences matter when applying short activation measurements to sustained workloads.

## Reproduction

Run `python -B -S analysis/check_page_lengths.py` against the recorded CSVs. Add `--write` to regenerate the length table. To regenerate the RTL records with the source activation files, NumPy and Icarus Verilog, use the commands below. On Windows add `--windows-library` with the Icarus Library directory.

```powershell
python -B experimental/rtl/check_paged_wave.py --extra-pages 8 16
python -B experimental/rtl/check_paged_wave.py --extra-pages 8 16 --overlap
python -B experimental/rtl/check_expanded_cache.py --extra-pages 8 16
python -B experimental/rtl/check_page_sequence.py
```
