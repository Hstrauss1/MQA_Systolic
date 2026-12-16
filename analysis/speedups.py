"""Audit the archived ratios and compare the newer matched-resource schedules."""
import argparse
import csv
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/real'
MODELS=('dense','triangular','tiled','cached','packed_floor','tiled_floor','linked')
COUNT={'code':8819,'conv':19366,'pooled':28185}


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def historical():
    rows=[]
    for r in read(ROOT/'results/data/reuse_full_sweep.csv'):
        if (r['BW'],r['merge_n'],r['lmc'])!=('512','0','16'):
            continue
        ratio=int(r['flash_cycles'])/int(r['kv_cycles'])
        assert abs(float(r['raw_speedup'])-ratio)<0.00501
        rows.append({key:r[key] for key in ('T','P','kv_cycles','flash_cycles',
                                            'raw_speedup','mac_ratio','peak_carry_bytes')})
    assert len(rows)==25
    return rows


def evaluate(storage):
    prefix='sram_' if storage=='sram' else ''
    rows=read(OUT/f'{prefix}per_length_512_0.csv')
    expected={(r['trace'],int(r['lanes']),r['model']):int(r['total_cycles'])
              for r in read(OUT/f'{prefix}summary_512_0.csv') if r['bucket']=='all'}
    speedups=[]
    sensitivities=[]
    for trace,count in COUNT.items():
        def weight(r):
            return int(r[trace]) if trace!='pooled' else int(r['code'])+int(r['conv'])
        schedules={}
        for w in (4,8):
            sample=[r for r in rows if int(r['lanes'])==w and weight(r)]
            assert sum(weight(r) for r in sample)==count
            assert len(sample)==len({r['tokens'] for r in sample})
            assert all(r['policy']=='spill' and r['bw']=='512' for r in sample)
            base=dict(storage=storage,trace=trace,requests=count,lanes=w,cols=int(sample[0]['cols']))
            def total(key):
                return sum(weight(r)*int(r[key]) for r in sample)
            linked=total('linked_cycles')
            cached=total('cached_cycles')
            steps=total('cached_key_steps')
            schedules[w]=(linked,cached,steps)
            for m in MODELS:
                cost=total(m+'_cycles')
                if trace!='pooled':
                    assert cost==expected[trace,w,m]
                wins=sum(weight(r) for r in sample if int(r['linked_cycles'])<int(r[m+'_cycles']))
                speedups.append(dict(**base,model=m,total_cycles=cost,mean_ms=5e-6*cost/count,
                                     vs_linked=cost/linked,linked_faster= wins,
                                     mean_MB=total(m+'_bytes')/count/1e6))
        # The best fixed choices here are separately selected for each trace.
        best_l=min(schedules,key=lambda w:schedules[w][0])
        best_c=min(schedules,key=lambda w:schedules[w][1])
        for policy,lw,cw in (('same',4,4),('same',8,8),('best_fixed',best_l,best_c)):
            l=schedules[lw][0]
            _,c,k=schedules[cw]
            delta=(l-c)/k
            assert isclose(c+k*delta,l)
            sensitivities.append(dict(storage=storage,trace=trace,policy=policy,linked_lanes=lw,
                                    cached_lanes=cw,linked_ms=5e-6*l/count,cached_ms=5e-6*c/count,
                                    cached_over_linked=c/l,extra_cycles_per_broadcast=delta,
                                    extra_cached_time_pct=100*(l/c-1),cached_freq_drop_pct=100*(1-c/l),
                                    **{f'ratio_plus_{d}':(c+d*k)/l for d in (1,2,4,8,16,32)}))
    return speedups,sensitivities


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    save(OUT/'historical.csv',historical())
    main=[]
    extra=[]
    for storage in (['register'] if args.register_only else ['register','sram']):
        m,e=evaluate(storage)
        main.extend(m)
        extra.extend(e)
    save(OUT/'speedups.csv',main)
    save(OUT/'broadcast.csv',extra)
    for row in extra:
        if row['trace']=='pooled':
            print(row['storage'],row['linked_lanes'],row['cached_lanes'],
                  'ratio %.4f, crossover %.2f cycles/key' %
                  (row['cached_over_linked'],row['extra_cycles_per_broadcast']))
