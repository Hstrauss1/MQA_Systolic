"""Full multi-pass (P) × bandwidth (BW) sweep across every config — wavefront (B) fill.

Sweeps over all combinations of:
    DRAM bandwidth    BW  ∈ {512, 1024, 2048} B/cyc   (~0.5 / 1 / 2 TB/s @1GHz)
    merge extensions  n   ∈ {0, 3}
    lower MAC count   lmc ∈ {1, 2, 4, 8, 16}
    sequence length   T   ∈ {512, 1024, 2048, 4096, 8192}
    passes            P   ∈ {1, 2, 4, 8, 16}
mode = causal prefill (query_tokens = T).

Classify compute and DRAM limits per pass. State stays on chip in this
projection; report the storage and possible spill volume separately.
Flash cycles use the archived dense 64x64 tile cost with future tiles skipped.
This comparison excludes softmax service and is not a measured GPU speedup.

Lower-MAC normalisation only, not total silicon:
    kv_phys_macs    = pe_count × lmc          (pe_count = H·T/P, merge-invariant)
    flash_phys_macs = 64×64 = 4096            (FlashAttention, 1 MAC/PE)
    speedup_per_mac = (flash_cycles / kv_cycles) / (kv_phys_macs / flash_phys_macs)

Outputs → reuse_full_sweep.csv  + a printed T=8192 summary.
"""

from __future__ import annotations
import csv
from pathlib import Path

from kv_reuse_model import kv_stationary_metrics

# ── Constants (CLAUDE.md §2) ──────────────────────────────────────────────────
H, d, bpe, BW = 64, 128, 2, 512
pe_mac_width, exp_latency = 128, 4
FLASH_PHYS_MACS = 64 * 64          # 64×64 FlashAttention array, 1 MAC/PE

T_values  = [512, 1024, 2048, 4096, 8192]
P_values  = [1, 2, 4, 8, 16]
BW_values = [512, 1024, 2048]                       # B/cyc  (~0.5 / 1 / 2 TB/s @1GHz)
CONFIGS   = [(n, lmc) for n in (0, 3) for lmc in (1, 2, 4, 8, 16)]   # (merge_n, lmc)

# The simulated tile timings are independent of the archived KV timing model.
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/data/reuse_full_sweep.csv'
flash_cycles: dict[int, float] = {}
with (ROOT / "old_dwell_model/prefill_full_results.csv").open() as f:
    for r in csv.DictReader(f):
        if r["arch"] == "kv_stat_n0_lmc1":
            t = int(r["T"])
            blocks = (t + 63) // 64
            flash_cycles[t] = (int(r["ss_qk_tile"]) + int(r["ss_av_tile"])) * blocks * (blocks+1) // 2


def run(T: int, P: int, n: int, lmc: int, BW: int) -> dict:
    merge_rows = 2 ** n
    cols = max(1, (T // P) // merge_rows)        # physical columns per sub-array
    return kv_stationary_metrics(
        H=H, T=T, d=d,
        array_rows=H * merge_rows,
        array_cols=cols,
        bytes_per_element=bpe,
        memory_bandwidth_bytes_per_cycle=BW,
        exp_latency_cycles=exp_latency,
        pe_mac_width=pe_mac_width,
        lower_mac_count=lmc,
        merge_extensions=n,
        num_passes=P,
        query_tokens=T,
        causal=True,
        wavefront_fill=True,
    )


rows = []
for BW in BW_values:
    for n, lmc in CONFIGS:
        for T in T_values:
            for P in P_values:
                m = run(T, P, n, lmc, BW)
                kv_cycles = m["total_cycles_causal"]
                pe        = m["pe_count"]
                phys_macs = pe * lmc
                mac_ratio = phys_macs / FLASH_PHYS_MACS
                raw_spd   = flash_cycles[T] / kv_cycles
                comp, mem = m["causal_compute_total"], m["causal_memory_total"]
                limits = {("mem" if b >= a else "compute") for a,b in zip(
                    m["compute_cycles_per_pass"], m["memory_cycles_per_pass"])}
                rows.append({
                    "BW": BW,
                    "merge_n": n, "lmc": lmc, "T": T, "P": P,
                    "array_rows": H * (2 ** n),
                    "sub_cols": m["sub_array_cols"],
                    "pe_count": pe,
                    "phys_macs": phys_macs,
                    "kv_cycles": int(kv_cycles),
                    "compute_cycles": comp,
                    "memory_cycles": mem,
                    "bound": next(iter(limits)) if len(limits) == 1 else "mixed",
                    "peak_carry_bytes": m["peak_carry_bytes"],
                    "spill_read_write_bytes": m["spill_read_write_bytes"],
                    "dram_bytes": m["total_dram_bytes"],
                    "flash_cycles": int(flash_cycles[T]),
                    "raw_speedup": round(raw_spd, 2),
                    "mac_ratio": round(mac_ratio, 1),
                    "speedup_per_mac": round(raw_spd / mac_ratio, 4),
                    "sram_mb": round(m["sram_bytes"] / 1e6, 2),
                })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"Wrote reuse_full_sweep.csv  ({len(rows)} rows: "
      f"{len(BW_values)} BW × {len(CONFIGS)} configs × {len(T_values)} T × {len(P_values)} P)\n")

# ── Summary: speedup-per-MAC grid @ T=8192, one block per BW ──────────────────
def cell(BW, n, lmc, P):
    r = next(r for r in rows if r["BW"] == BW and r["merge_n"] == n
             and r["lmc"] == lmc and r["T"] == 8192 and r["P"] == P)
    tag = "x" if r["bound"] == "mixed" else r["bound"][0]
    return f"{r['speedup_per_mac']:.3f}{tag}"

for BW in BW_values:
    print(f"causal relative throughput per lower MAC @ T=8192, BW={BW} (c=compute, m=mem, x=mixed)")
    print(f"{'config':>12} " + " ".join(f"P={P:<7}" for P in P_values))
    for n, lmc in CONFIGS:
        print(f"  n={n} lmc={lmc:<3} " + " ".join(f"{cell(BW,n,lmc,P):<9}" for P in P_values))
    print()
