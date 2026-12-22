# How many prompts benefit from clock-gated lean4?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**Scope.** This experiment repeats whole-job activity at every length. The [active-cycle study](../STRIPED_ATTENTION.md#the-long-prompt-test-that-changes-the-conclusion) tests that assumption directly and finds a much smaller lead or a loss.

Under a 15 mW engine budget, lean4 projects **1.230× aggregate throughput**
against an ideal four-column arithmetic schedule. It beats that bound for
**27,775 of 28,185 prompts**. The result depends on how well an eight-row
power measurement predicts long prompts. If only lean4 spends about 23%
more dynamic energy per clock beyond eight tokens, the aggregate edge
disappears.

These are model results for causal prefill, one head and one layer.
The [Azure context lengths and paging assumptions](stripe-trace.md) are
unchanged. This run uses [explicit clock gates](../results/stationary/icg_lean4_power.csv),
a 278,923.572 µm² ceiling, a 166.67 MHz clock ceiling and a shared link
delivering 16 bytes per 6 ns (2.667 GB/s). The main input uses the reuse
pattern, 30 ps slew and zero incremental wire load. The resulting clocks
are 99.49 MHz for lean4 and 103.64 MHz for four-column rolling. These
power-limited clock estimates require separate timing validation.

| Reference | Aggregate ratio | Lean4 faster | Largest length without a win |
|---|---:|---:|---:|
| Finite two-column rolling | 1.531× | 28,125 | 11 |
| Four-column broadcast with ideal overlap | 1.231× | 27,943 | 27 |
| Four-column arithmetic with perfect packing | 1.230× | 27,775 | 41 |

The finite control runs the two-column rolling schedule at 166.67 MHz.
Broadcast shares one key stream among four queries, with an ideal eight-key
cache and full transfer overlap. Perfect packing grants all four lanes
useful work every 115 clocks without transfer or drain overhead. Both
bounds use the fastest eligible tiled engine in the
[clock-gated sweep](../results/stationary/clocked_trace.csv), four-column
rolling. Each ratio divides total reference time by total lean4 time.
A win counts one prompt with strictly lower modeled service time. Losing
to a bound leaves the comparison against a realizable controller open.

## How much activity can the design tolerate?

The stress test raises lean4's dynamic energy per clock **only on prompts
longer than eight tokens**. It holds leakage, the 15 mW budget and the
reference clocks fixed. These multipliers are hypothetical. At this link
the engines already meet their native beat limits. A multiplier of 1.2
therefore divides lean4's long-prompt frequency by 1.2.

| Extra dynamic energy | vs broadcast | Wins | vs perfect packing | Wins |
|---|---:|---:|---:|---:|
| 0% | 1.2312× | 27,943 | 1.2299× | 27,775 |
| 10% | 1.1192× | 27,729 | 1.1181× | 27,463 |
| 20% | 1.0260× | 25,398 | 1.0249× | 23,966 |
| 23% | 1.0009× | 6,278 | 0.9999× | 3,889 |
| 25% | 0.9849× | 0 | 0.9839× | 0 |
| 40% | 0.8794× | 0 | 0.8785× | 0 |

At +23%, the aggregate hides a loss for most requests. The 6,010 prompts
longer than 2,048 tokens account for 84.26% of baseline lean4 service time.
Let S and L be unmodified lean4 time for prompts up to eight tokens and
longer prompts respectively. For total reference time R, the multiplier
at equal service time is (R − S) / L. This gives **+23.12%** for broadcast
and **+22.99%** for perfect packing. Across all 18 input, slew and load
settings these thresholds span +22.24–23.60% and +22.12–23.48%.
The baseline beats perfect packing on 27,770–27,788 requests across
those settings.

Only 44 prompts fit the original eight rows. The priority measurement
is switched activity through repeated page changes and full off-diagonal
pages for both engines. The model excludes external memory energy,
clock changes between requests and queueing. The arithmetic bound also
depends on the assumed 115-clock key step. A faster datapath changes it.

## Reproduce

Run `python -B -S analysis/check_clocked_lengths.py` from the repository root.
The [checker](../analysis/check_clocked_lengths.py) uses independent
prefix sums and frequency calculations to verify the selected controls,
clocks and rates in all [540 short points](../results/stationary/clocked_short.csv)
and 202 trace points. It weights all 4,119 distinct lengths by request
count and writes [coverage by length](../results/stationary/clocked_lengths.csv)
for 18 settings, six multipliers and 12 bins plus a total. Filter
`max_length` to `all` for totals. The checker shares the input loader and
power records. It tests the calculations, without independently validating
the underlying activity measurements or the proposed paging hardware.
