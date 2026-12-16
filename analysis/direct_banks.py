"""Audit the scaled direct token-bank schedule, without assuming a free crossbar."""
from pathlib import Path
import csv

BASE=Path(__file__).resolve().parents[1]/'results/gap'
GEOMETRY={4:(354,115),8:(216,71)}


def groups(n,c):
    return [(max(0,h-c),h) for h in reversed(range(n,0,-c))]


def counts(n,c):
    """Plain paired schedule. The offset of a descending key is a+2+j."""
    tiles=groups(n,c)
    single=len(tiles)%2
    key_steps=prefix=tiles[0][1] if single else 0
    conflicts=depth=active=0
    for z in range(single,len(tiles),2):
        a,b=tiles[z]
        _,h=tiles[z+1]
        assert h==b+c
        prefix+=b
        key_steps+=b+h
        active+=c*h-c*(c-1)//2
        # Prefix and wave overlap only through slot b-1. At that slot the
        # wave has no more than c-2 consumers. At most one bank can collide.
        offset=(-(a+2))%c
        span=max(0,b-a-2-offset)
        conflicts+=span
        depth=max(depth,span)
    return dict(naive_conflicts=conflicts,shadow_tokens=depth,
                broadcast_keys=sum(h for _,h in tiles),injected_keys=key_steps,
                direct_keys=prefix+active)


def brute(n,c):
    tiles=groups(n,c)
    single=len(tiles)%2
    reads=tiles[0][1] if single else 0
    conflicts=depth=0
    for z in range(single,len(tiles),2):
        a,b=tiles[z]
        _,h=tiles[z+1]
        for t in range(a+h+2):
            bank={}
            if t<b:
                bank[t%c]=t
                reads+=1
            extra=[]
            for j in range(c):
                k=t-a-2-j
                if not 0<=k<h-j:
                    continue
                reads+=1
                if k%c in bank:
                    assert bank[k%c]==t and t<b and k<c-2
                    extra.append(k)
                    conflicts+=1
                    depth=max(depth,k+1)
                else:
                    bank[k%c]=k
            assert len(extra)<=1
    return conflicts,depth,reads


def main():
    trials=0
    for c in range(2,15):
        for n in range(1,9*c+1):
            x=counts(n,c)
            assert brute(n,c)==(x['naive_conflicts'],x['shadow_tokens'],x['direct_keys'])
            trials+=1
    assert counts(8,4)['direct_keys']==30
    with (BASE/'mapped_lengths.csv').open() as f:
        ref=list(csv.DictReader(f))
    summary=[]
    detail=[]
    for w,(c,ii) in GEOMETRY.items():
        data=[]
        for r in ref:
            if int(r['lanes'])!=w:
                continue
            n=int(r['tokens'])
            rec=counts(n,c)
            assert rec['shadow_tokens']<=c-2
            # Every key comprises 256 bytes of K and 256 of V.
            # This floor isolates the KV scratch reads on a single 256 B/cycle
            # path. No overlap can pay less than the larger isolated cost.
            floor=2*rec['direct_keys']
            rec.update(lanes=w,columns=c,tokens=n,read_floor=floor,
                       paired=int(r['paired']),dual=int(r['dual']),
                       optimistic_shared=max(floor,int(r['paired'])),
                       any_conflict=int(rec['naive_conflicts']>0))
            for k in ('code','conv','pooled'):
                rec[k]=int(r[k])
            detail.append(rec)
            data.append(rec)
        assert len(data)==4119
        for k in ('code','conv','pooled'):
            n=sum(r[k] for r in data)
            def total(column):
                return sum(r[k]*r[column] for r in data)
            summary.append(dict(lanes=w,columns=c,trace=k,requests=n,
                        conflicting_requests=total('any_conflict'),
                        conflicted_fraction=total('any_conflict')/n,
                        worst_shadow_tokens=max(r['shadow_tokens'] for r in data if r[k]),
                        max_duplicate_bytes=(c-2)*512,peak_avg_bytes_cycle=c*512/ii,
                        operand_buses_bytes_cycle=2*w*c,
                        read_amplification=total('direct_keys')/total('injected_keys'),
                        shared_kv_floor_ms=total('read_floor')*5e-6/n,
                        optimistic_shared_ms=total('optimistic_shared')*5e-6/n,
                        paired_ms=total('paired')*5e-6/n,dual_ms=total('dual')*5e-6/n))
    for name,rows in [('direct_summary',summary),('direct_lengths',detail)]:
        with (BASE/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    print('PASS',trials,'explicit bank schedules and',len(detail),'weighted length rows')
    for r in summary:
        if r['trace']=='pooled':
            print(r)


if __name__=='__main__':
    main()
