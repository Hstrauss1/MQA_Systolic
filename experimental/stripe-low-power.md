# Eight-token attention under a 15 mW budget

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

This page records SRAM gating and early register-gating projections. The [later study](../STRIPED_ATTENTION.md) maps explicit clock gates for every candidate and control, and replays their activity.

**With SRAM clock gating alone, the shared-scalar wave (`lean4`) beats plain cached attention by 3.98% but trails the fastest cached control (`rolling2`) by 1.32%.** Both striped arrays finish in 1,408 cycles. Sharing the scalar datapath cuts active leakage by 0.88 mW and dynamic energy by 52.69 nJ per job versus the original `stripe4`. Under a sustained power cap this matters more than the raw cycle count.

These estimates use the `reuse` trace, a 30 ps input slew, zero extra gate wiring and a common 166.67 MHz ceiling. The capped columns use each design's own sustainable clock. The [full ledger](../results/stationary/stripe_low_power.csv) includes all eight designs.

| SRAM-gated design | Cycles | Dynamic nJ/job | Leakage mW | mW at 166.67 MHz | Capped MHz | Capped jobs/ms | Capped nJ/job |
|---|---:|---:|---:|---:|---:|---:|---:|
| cached | 3,080 | 209.55 | 3.680 | 15.02 | 166.38 | 54.02 | 277.67 |
| rolling2 | 2,849 | 198.12 | 3.723 | 15.31 | 162.17 | 56.92 | 263.53 |
| stripe4 | 1,408 | 207.62 | 7.179 | 31.76 | 53.04 | 37.67 | 398.21 |
| lean4 | 1,408 | 154.94 | 6.297 | 24.64 | 79.09 | 56.17 | 267.04 |

Matching today's `rolling2` requires **80.14 MHz**, up from 79.09 MHz. At that rate `lean4` needs to save **2.04 nJ/job** of dynamic energy (1.32%) at existing leakage, or **0.116 mW** of leakage at existing dynamic energy. Those are alternative targets against a fixed competitor. Giving both designs extra clock gating raises the threshold.

## What additional clock gating could buy

These are projections from clock counts. The table compares one `lean4` against the fastest eligible control under each policy. Net savings subtract clock gate switching energy from avoided DFF clock energy. Required savings account for the added leakage and use the SRAM-only `lean4` as the starting point. The range covers two traces times three slews times three wiring loads. These 18 cases reuse one shape and are separate from the workload sweep.

| Added policy | Gates | Net saving nJ/job | Required nJ/job | Capped MHz | Best control | Rate ratio | Range |
|---|---:|---:|---:|---:|---|---:|---:|
| None | 0 | 0 | 2.04 | 79.09 | rolling2 | 0.987× | 0.987–0.990× |
| Arithmetic off during I/O | 162 | 13.99 | 6.30 | 86.86 | rolling2 | 1.055× | 1.050–1.064× |
| Also gate the exponential pipeline | 162 | 15.85 | 6.30 | 88.02 | rolling2 | 1.069× | 1.036–1.079× |
| Gate individual data bundles | 197 | 31.12 | 8.38 | 98.86 | rolling | 1.184× | 1.157–1.187× |

**First test the coarse arithmetic enable.** It must deliver 45.05% of the projected net savings and sustain 82.37 MHz to match the improved control. The full projection leaves 0.450 mW for additional overhead at parity. Count enable generation, distribution, clock tree and hold fixes on both sides, then recompute that margin with their actual timing. A faster cached design could spend less time leaking per job.

The most aggressive projection is fragile. With data-bundle gating, increasing the common ceiling to 185 MHz makes `rolling2` the winner among controls and cuts the rate advantage to 8.13%. At 200 MHz it falls to 0.02%. In a separate stress test with 1.5% extra area, a 200 MHz control ceiling and 10 fF extra wiring per gate, the ratio falls to 0.991×. In the [fanout sweep](../results/stationary/stripe_low_power_wiring.csv), 18 of 48 configurations exceed the original area limit, all for `stripe4`. Those rows omit the equal-budget ratio. They fit the relaxed stress test.

An average-only power limit would allow a different strategy. Running SRAM-gated `lean4` at 24.64 mW while active and sleeping between jobs projects 1.233× the best control's rate at a 15 mW long-run average. This assumes 10% residual leakage, 2 nJ and 1 µs to wake per job, and the same option for every control. Power switches, retained state and supply transients remain unverified. This operating point exceeds the sustained active budget.

## Where the estimates come from

This is a pre-layout sensitivity study at N=8, H=1, d=128 and four lanes. One job includes KV fill, query input, causal attention and unnormalized output for one head. The inputs are the two SantaCoder traces used by [the mapped replay](asic/wave_activity.py). The clock target is 166.67 MHz at a nominal 1.1 V. Approximate cell internal energy, pin capacitance, leakage and synchronous synthetic RAM costs come from the replay. Actual SRAM gate insertion and its CE counts are the starting point. All additional DFF gating, voltage changes and power switches below are projections. The outputs represent equal mathematical work with different accumulation orders. They do not measure a language model, battery consumption or the energy of a phone.

The controls are the two-column cached, rolling2 and paired2 variants and the four-column rolling, paired and direct variants. These all load KV once. They can use any feasible integer number of identical copies under 278,923.572 square micrometers, the cell-plus-macro area of two SRAM-gated cached designs. Two copies get independent jobs and I/O. An unused copy can be completely off. The area limit is before routing, clock tree, power switches and extra enable logic. Each costed policy lets controls retain earlier policies if faster or smaller. No external memory energy is assumed.

For dynamic energy D in nJ/job, active leakage L in mW, C cycles and n active copies, the steady rate in jobs per microsecond is `min(n Fmax/C, (15 - n L)/D)`. The power budget applies to sustained active operation averaged over the replay, with no cycle-by-cycle peak guarantee. Energy includes leakage during the longer clock period. A control achieving rate R sets three independent thresholds for a single candidate. It must sustain at least `C R` MHz and satisfy `L + R D <= 15`. Holding L or D fixed separately gives the dynamic or leakage limit. A threshold calculated against today's best control does not predict a common process or voltage change.

## Clock opportunities and their cost

Each [mapped activity record](../results/stationary/lean4_activity.csv) provides an average DFF clock energy per cycle. The optimistic model apportions this term uniformly to mapped DFF_X1 instances. It leaves data transitions and logic energy unchanged. It credits no clock tree saving. The [gate characterization](../results/asic/gated_characterization.csv) charges CLKGATE_X1 input, enabled output and enable transitions plus leakage and 3.458 square micrometers per gate. At most 24 clock pins of 0.950 fF each feed one gate in the main case. A 25 fF characterized load approximates the slew, and the original DFF term already covers charging the clock pins. The smaller groups retain that internal-energy characterization.

- The free half and full I/O masks test how far eliminating DFF clock energy alone during I/O can go. The wave has 552 standalone I/O cycles. Cached, rolling2 and paired2 have 776, 548 and 516, while rolling, paired and direct have 482, 516 and 516. The remaining cycles match the controller issue counts, including one or more prime clocks.
- Phase gating stops coarse arithmetic domains during those windows. The next policy also clocks each 330-flop exponential pipeline for five edges per issued scalar, even when the PE result is inactive. A real enable must also pass reset and preserve final valid flags.
- Payload gating counts the data actually required by registered stages. The [bundle ledger](../results/stationary/stripe_low_power_bundles.csv) gives widths, repeated domains, clock pulses and enable intervals. The [source](../analysis/stripe_low_power.py) maps each bundle to its operation. It leaves control and unassigned bits running. One gate group per distinct enable is rounded up separately. Grouping distant registers is optimistic. Adjacent enabled windows are sometimes charged as separate transitions.
- The wave reads 20 query visits. A four-context Q/K front end captures 640 packed words. Both waves write 20 M/L pairs and transfer 256 output beats. Original stripe4 handles 20 left and 16 right VPU starts, four masked bypasses, and a six-stage vector link. The [shared scalar](rtl/lean_upper.v) instead performs all 40 scalar jobs and both 20-vector streams, including masked identities. Its right V SRAM still skips masked reads.
- Cached controls receive the same opportunity. Their four-lane [arithmetic](rtl/attention_pe.v) advances through inactive slots. Every issued slot pays for 32 input products, three reductions, scaling, exponentiation, normalization and 32 vector updates per PE. The prior accumulator is fetched only for the 28 active nonfirst updates. There are 36 committed M/L writes. The control with the lowest clock count need not minimize energy.

## Reproduction and limits

Run `python -B analysis/stripe_low_power.py` and `python -B analysis/check_stripe_low_power.py` from the repository root. The checker reconstructs nominal energies, selected control maxima, cap arithmetic and burst feasibility. When local mapped netlists are available it also counts flop output names. The core inputs are the candidate activity and power CSVs under results/stationary, per-control activity CSVs, [SRAM ICG estimates](../results/asic/gated_power.csv) and the gate characterization. Outputs include the [energy ledger](../results/stationary/stripe_low_power.csv), [break-even limits](../results/stationary/stripe_low_power_limits.csv), [clock fanout](../results/stationary/stripe_low_power_wiring.csv), [frequency](../results/stationary/stripe_low_power_timing.csv), [rail](../results/stationary/stripe_low_power_rail.csv) and [burst](../results/stationary/stripe_low_power_burst.csv) sweeps.
