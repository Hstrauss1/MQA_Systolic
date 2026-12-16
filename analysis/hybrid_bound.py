"""Would reconfiguring between query- and KV-resident attention buy anything?

Fit a token-length cutoff on one Azure service and score it on the other.
Charge zero reconfiguration cycles or area. The oracle is only an upper
bound on savings from these two forecasts, never a deployable scheduler.
"""
import csv
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/'results/real'


def cutoff(rows,trace):
    cost=sum(r[trace]*r['cached'] for r in rows)
    optimum=cost,0
    for r in rows:
        cost+=r[trace]*(r['linked']-r['cached'])
        optimum=min(optimum,(cost,r['tokens']))
    return optimum[1]


def evaluate(source,storage,w,exposed):
    rows=[]
    for row in source:
        if int(row['lanes'])!=w:
            continue
        code,conv=int(row['code']),int(row['conv'])
        rows.append(dict(tokens=int(row['tokens']),code=code,conv=conv,pooled=code+conv,
                         linked=int(row['linked_cycles']),
                         cached=int(row['cached_cycles'])+exposed*int(row['cached_key_steps'])))
    rows.sort(key=lambda r:r['tokens'])
    assert len({r['tokens'] for r in rows})==len(rows)
    for train,test in (('code','conv'),('conv','code'),('pooled','pooled')):
        limit=cutoff(rows,train)
        l,c,h,o,wins,n=[sum(r[test]*f(r) for r in rows) for f in
                        (lambda r:r['linked'],lambda r:r['cached'],
                         lambda r:r['linked' if r['tokens']<=limit else 'cached'],
                         lambda r:min(r['linked'],r['cached']),
                         lambda r:r['linked']<r['cached'],lambda r:1)]
        best=min(l,c)
        assert o<=best and o<=h
        if train==test:
            assert h<=best
        yield dict(storage=storage,lanes=w,exposed_cycles=exposed,train=train,test=test,
                   requests=n,linked_wins=wins,cutoff=limit,linked_ms=l*5e-6/n,
                   cached_ms=c*5e-6/n,cutoff_ms=h*5e-6/n,oracle_ms=o*5e-6/n,
                   cutoff_saving_pct=100*(1-h/best),oracle_saving_pct=100*(1-o/best))


if __name__=='__main__':
    results=[]
    for storage,prefix in (('register',''),('sram','sram_')):
        with (OUT/(prefix+'per_length_512_0.csv')).open() as f:
            source=list(csv.DictReader(f))
        for w in (4,8):
            for exposed in (0,2,4,6,8,16,32):
                results.extend(evaluate(source,storage,w,exposed))
    with (OUT/'hybrid.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        if r['storage']=='sram' and r['lanes']==8 and r['exposed_cycles']==0:
            print(r)
