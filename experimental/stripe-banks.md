# Which SRAM layouts support the striped schedule?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**The 32-clock handoff forces consecutive key pairs to use identical segment permutations whenever three old queries remain active.** The last handoff has more freedom. Alternative row encodings also preserve throughput. The [enumerator](../analysis/check_stripe_permutations.py) tests this restricted claim from the [literature comparison](stripe-literature.md) and records [all counts and schedule results](../results/stationary/stripe_permutations.csv).

## Assumptions and proof

The [striped RTL](rtl/wave_array.v) preloads one copy of each key, then launches four serial contexts in rotation. Each context takes 128 consecutive clocks and requests two 64-bit K words every fourth clock, one per column. For each group of eight single-port banks, let `p` be the local key pair, `s` one of four 32-element segments, `w` the word within a segment and `r` the column. The implemented bank is `2s + r` and its 5-bit row is `8p + w`. Different groups have disjoint banks.

First restrict the bank selector to `2 f_p(s) + r`, where each `f_p` is a permutation of four slots. There are 24 choices per key pair and 576 ordered combinations for neighboring pairs. At a dense crossing the new segment 0 must avoid old segments 1, 2 and 3. That forces it into the slot of old segment 0. At the next launch, new segment 1 must avoid new 0 and old 2 and 3, fixing its slot too. The same argument fixes segment 2 and the permutation fixes segment 3. Identical mappings suffice because 32-clock minimum spacing guarantees distinct segment ages.

| Gap from last old launch to first new launch | Legal ordered combinations of 576 | Choices for a fixed old permutation |
|---:|---:|---:|
| 32 clocks | 24 | 1 |
| 34 clocks | 576 | 24 |
| 36 clocks | 24 | 1 |
| 64 clocks | 192 | 8 |
| 96 clocks | 432 | 18 |
| 128 clocks | 576 | 24 |

For each gap the checker enumerates actual coincident fetches of two saturated passes. At 96 clocks only one old context remains when the first new one starts. This also covers the real two-query tail. An exhaustive search over all 331,776 assignments to four key pairs leaves 24 legal layouts for an all-dense group and **432** for the final group with gaps 32, 32 and 96. Different bank groups need no common permutation.

## Two alternatives

* Rotating slots as `(s+p) mod 4` collides at the first dense crossing. A two-clock guard at each dense crossing within one group separates the old and new four-clock fetch phases and keeps launches even for the state banks. A four-clock guard realigns K reads and loses that benefit. These guards would require controller changes.
* Mapping a word to `s XOR (w mod 4)` works without guards. Simultaneous readers have identical word positions within their distinct segments, so all apply the same permutation. Adding four clocks at a dense transition breaks that alignment. The simpler static stripe tolerates arbitrary extra K read spacing as long as each context runs uninterrupted and starts at least 32 clocks after the previous one.

| Resident tokens | Stripe conflicts | Rotation conflict clocks | Extra clocks for conflict-free rotation | Word XOR conflict clocks at original cadence |
|---:|---:|---:|---:|---:|
| 8 | 0 | 48 | 4 | 0 |
| 16 | 0 | 120 | 10 | 0 |
| 32 | 0 | 264 | 22 | 0 |

## Address switching

Keeping the physical banks fixed, apply one invertible row encoding on writes and reads. Gray coding uses `row XOR (row >> 1)`. In the original schedule it achieves one bit change per successive enabled read in a bank, the minimum because successive reads have different rows. Counting disabled cycles changes the ranking. During those cycles the RTL continues to drive an address using the current query position and input word index.

| Resident tokens | Binary row | Gray row | Row optimized on eight tokens |
|---:|---:|---:|---:|
| 8 | 8,402 | 7,814 | **7,620** |
| 16 | 34,290 | **30,582** | 30,924 |
| 32 | 141,746 | **123,830** | 128,220 |

These are modeled address pin bit changes over **all K banks from first to last K request**, including idle clocks. The last column uses a single static encoding fitted only on the eight-token schedule. Each output bit is a wire or XOR of two input bits. The checker ranks all 15 possible parity functions by toggle count and takes the cheapest five linearly independent ones. This minimum-weight basis is optimal within that restricted family. The five output parity masks in decimal are 16, 12, 20, 6 and 3. The fit saves 9.31% at eight tokens. Gray coding performs better on both longer schedules.

The count excludes fill and final drain outside that interval, XOR logic, glitches, routing capacitance, SRAM internal activity and other signals. It assigns **no energy or timing gain**. Alternate layouts are software experiments. Only the original no-stall streaming schedule is cross-checked against the [striped](../results/stationary/wave_stripe4.csv) and [shared scalar](../results/stationary/wave_lean4.csv) RTL cycle and K-read totals. At 15 mW the decisive test is full mapped replay with the alternative address logic included.

To verify the table run `python -B -S analysis/check_stripe_permutations.py` from the repository root. Add `--write` to regenerate the CSV.
