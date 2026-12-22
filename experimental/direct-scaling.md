# Where direct reads stop scaling

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

The [four-column implementation](direct.md) maps each token to its own pair of K/V SRAMs. It can deliver four different tokens per beat. The 32-head study instead gives the accelerator [one aggregate scratch path of 256 bytes per clock](gap.md). These memory systems have very different costs.

For the modest extension below, take C columns and stripe tokens across C single-port banks by index modulo C. Keep the same paired schedule, before final output staggering. A prefix read is shared by all consumers. Each descending column gets its own read. The [counter](../analysis/direct_banks.py) computes the following results on the same 28,185 Azure requests.

| Lanes and columns | Jobs with a collision | Extra storage to avoid collisions | Mean logical KV reads relative to injection | KV reads alone on 256 B/clock | Paired relay model |
|---|---:|---:|---:|---:|---:|
| 4 lanes, 354 columns | 17,790 | 176 KiB | 175.13× | 11.920 ms | 3.775 ms |
| 8 lanes, 216 columns | 18,789 | 107 KiB | 107.80× | 11.501 ms | 3.734 ms |

These ratios compare requests at the central KV store. The relay version also incurs neighbor SRAM reads and writes. They do not represent an increase in off-chip traffic. The projected read times assume all direct reads use the existing shared path. Local distributed banks with separate wires would change the bandwidth limit and need their own area, clock and power evidence.

## An exact way to resolve conflicts

For a pair beginning at offset a, ending its ascending tile at b and finishing at h, the prefix requests t for t < b. The descending column j requests token t−a−2−j. The simultaneously active descending keys are consecutive and span at most C banks. Only a prefix and a descending key can collide.

The conflicting column, if active, is j = (−a−2) mod C. Its key starts at zero and reaches at most b−a−3−j by the last prefix slot. Storing the first C−2 KV tokens in one additional independently readable bank therefore suffices. The affected column uses this copy during the overlap. The hardware must also fill it, route it and power it. The count excludes these costs. The [slot-level checks](../analysis/check_direct_banks.py) enumerate 936 small schedules plus selected boundaries at 216 and 354 columns, including a case that uses the last copied token.

## Bandwidth remains the constraint

Over a pair, the relay design requests b+h tokens from the source, while direct reads request b+Ch−C(C−1)/2. Each key plus value occupies 512 bytes for d=128 and FP16. The fully active 216-column wave needs 216 × 512 / 71 = **1,558 B/clock** on average over a key step. It needs 3,456 B on a simultaneous 16-byte beat across all columns. Even with ideal overlap and zero row penalties, the single 256 B/clock path cannot support this.

**A useful next experiment is a small direct-read cluster with a shared inter-cluster stream.** The four-column case shows the local tradeoff. Before extrapolating, charge the registers or SRAM needed to retain recent keys in each cluster, measure how often they are overwritten and account for the routing power of the selection network. Retain both rolling and dual broadcast as comparators.

[Aggregates](../results/gap/direct_summary.csv) · [4,119 lengths at both widths](../results/gap/direct_lengths.csv)

```powershell
python -B analysis/direct_banks.py
python -B analysis/check_direct_banks.py
```
