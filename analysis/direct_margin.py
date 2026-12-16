"""Sensitivity to additional dynamic overhead that occurs only on direct reads."""
from pathlib import Path
import csv
import math

BASE=Path(__file__).resolve().parents[1]/'results/asic'


def read(name):
    with (BASE/name).open() as f:
        return list(csv.DictReader(f))


def main():
    rows=[]
    for scheme in ('activity','gated_activity'):
        source={r['design']:r for r in read(scheme+'_summary.csv')}
        ref,cand=source['rolling'],source['direct']
        budgets=read(scheme+'_budgets.csv')
        [nominal]=[r for r in budgets if r['baseline']=='rolling' and r['candidate']=='direct'
                   and int(r['blocks'])==1 and float(r['power_fraction'])==1]
        fref=1000/6
        base=int(ref['cycles'])
        cycles=int(cand['cycles'])
        limit=float(ref['ref_w'])
        leakage=float(cand['leakage_w'])
        dynamic=float(cand['dynamic_w'])
        goal=fref*cycles/base
        headroom=(limit-leakage)*fref/goal-dynamic
        incremental_reads=set()
        for label in ('baseline','reuse'):
            def reads(d):
                [x]=[r for r in read(d+'_activity.csv') if r['source']==label]
                return int(x['ram_reads'])
            incremental_reads.add(reads('direct')-reads('rolling'))
        assert incremental_reads=={1152}
        extra_pj=headroom*6*1000
        print(scheme,'extra mW',headroom*1000,'extra pJ/cycle',extra_pj,
              'pJ/extra bank read',extra_pj*cycles/1152)
        for mw in (0,.1,.25,.5,headroom*1000,.75,1.,1.5,2.,3.,4.):
            speed=min(fref,fref*(limit-leakage)/(dynamic+mw/1000))
            ratio=(speed/fref)*(base/cycles)
            if mw==0:
                assert math.isclose(ratio,float(nominal['throughput_ratio']))
            if mw==headroom*1000:
                assert math.isclose(ratio,1.)
            rows.append(dict(scheme=scheme,cap_mw=limit*1000,added_dynamic_mw_at_6ns=mw,
                             added_pj_cycle=mw*6,direct_mhz=speed,direct_us=cycles/speed,
                             rolling_us=base/fref,speedup=ratio,
                             break_even_extra_mw=headroom*1000,break_even_direct_mhz=goal,
                             break_even_extra_pj_per_read=extra_pj*cycles/1152))
    with (BASE/'direct_margin.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
