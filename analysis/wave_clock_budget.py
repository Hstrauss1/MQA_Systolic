"""Optimistic clock-only envelope, fixed voltage, averaged Liberty replay."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
S, A = ROOT / "stationary", ROOT / "asic"
# N=8, H=1, W=4, C=2. Exclude overlapped loads/drains.
IO = dict(score4=256+32+264, cached=256+8*(32+33), paired2=256+2*2*(32+33))
TOTAL = dict(score4=1408, cached=3080, paired2=2818)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (S / ("clock_budget" + name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    powers = read(S / "score4_power.csv") + read(A / "gated_power.csv")
    out, ratios = [], []
    for source in ("baseline", "reuse"):
        designs = {}
        for name, cycles in TOTAL.items():
            a, = [r for r in read((S if name=="score4" else A) / (name+"_activity.csv"))
                  if r["source"]==source]
            g, = [r for r in powers if r["design"]==name and r["source"]==source
                  and float(r["slew_ps"])==30 and float(r["incremental_wire_ff"])==0]
            assert int(a["cycles"])==int(a["sampled_cycles"])==int(g["cycles"])==cycles
            assert a["output_sha256"]==g["sha256"]
            assert (a["ram_reads"], a["ram_writes"])==(g["reads"],g["writes"])
            f = float(g["reference_mhz"])
            clk = float(a["clock_fj_cycle"])*1e-6
            dyn = float(g["dynamic_w"])*1000
            leak = float(g["leakage_w"])*1000
            assert math.isclose((dyn+leak)*cycles/f, float(g["gated_nj"]))
            designs[name] = (cycles,clk,dyn,leak)
        for fraction in (0, .5, 1):
            rows = {}
            for name,(cycles,clk,dyn,leak) in designs.items():
                saving = fraction*IO[name]*clk
                mw = dyn + leak - saving*f/cycles
                row = dict(source=source, design=name, fraction=fraction, cycles=cycles,
                           io=IO[name], dff_nj=clk*cycles, saved_nj=saving,
                           gated_mw=mw, leakage_mw=leak, gated_nj=mw*cycles/f)
                rows[name]=row
                out.append(row)
            w = rows["score4"]
            for ref in ("cached","paired2"):
                b=rows[ref]
                cap=b["gated_mw"]
                speed=b["cycles"]/w["cycles"]
                leak=w["leakage_mw"]
                dyn=w["gated_mw"]-leak
                rate=min(1,(cap-leak)/dyn)
                ratios.append(dict(source=source, reference=ref, fraction=fraction,
                    energy_ratio=w["gated_nj"]/b["gated_nj"], cap_mw=cap,
                    score_mhz=rate*f, cap_rate=speed*rate,
                    budget_to_tie_mw=leak+dyn/speed, max_nominal_score_mw=leak+speed*(cap-leak),
                    extra_nj_to_energy_tie=w["gated_nj"]-b["gated_nj"],
                    extra_nj_to_cap_tie=(dyn-(cap-leak)*speed)*w["cycles"]/f))
    write("",out)
    write("_comparison",ratios)


if __name__=="__main__":
    main()
