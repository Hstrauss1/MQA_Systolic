"""Sensitivity only. Substitute the single-lane transaction spacing in the array model."""
from collections import Counter
import csv
from itertools import product
from pathlib import Path

from adaptive_prefill import Machine, NAMES
from experiment_contention import PERIODS, LENGTHS, run_case

OUT = Path(__file__).resolve().parents[1]/'results'/'pe'


def main():
    with (OUT/'estimates.csv').open() as f:
        costs = {r['design']:r for r in csv.DictReader(f)}
    with (OUT/'numerics.csv').open() as f:
        times = list(csv.DictReader(f))
    intervals = {}
    for variant in ('direct','pipe'):
        ticks = {int(float(r['mean_cycles'])) for r in times
                 if r['mode']==variant and r['stalls']=='0'}
        assert len(ticks)==1
        # Final handshake occupies its own edge. Next start can fire a cycle later.
        interval = ticks.pop()+1
        intervals[variant] = interval
        area = float(costs[variant]['area_um2'])
        period = float(costs[variant]['period_ns'])
        print(variant,'interval',interval,'nominal ns/update',interval*period)
        for h,c in [(32,512),(64,2048)]:
            print(h,c,'replicated PE cell area only (mm^2)',h*c*area/1e6)
    interval = intervals['pipe']
    rows = []
    for t, period, phase in product(LENGTHS, PERIODS, range(8)):
        m = Machine(tokens=t, cols=512, heads=32, macs=1, banks=16, carry_mib=8,
                    upper=interval)
        row = run_case(m,period,phase*period//8)
        row['spacing'] = interval
        row['fastest'] = min(NAMES,key=row.get)
        rows.append(row)
    with (OUT/'cadence.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(Counter(r['fastest'] for r in rows))
    print(Counter(r['probe_policy'] for r in rows))
    for key in (*NAMES,'probe','oracle'):
        print(key,sum(r[key] for r in rows))


if __name__=='__main__':
    main()
