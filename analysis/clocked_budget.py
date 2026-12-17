"""Gate-replay cap, integer copies, ideal issue bounds, and finite paging."""
from collections import Counter
import csv
from functools import lru_cache
import math
from stripe_trace import FULL, MAIN, OUT, requests, port, stripe, tiled, read, shared_bound

AREA=278923.572
TWO=('cached','rolling2','paired2')
FOUR=('rolling','direct','paired')
CONTROLS=TWO+FOUR
CANDIDATES=('stripe4','lean4')


def save(suffix,rows):
    with (OUT/('clocked_'+suffix+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def load():
    corners={}
    for name in CONTROLS+CANDIDATES:
        for r in read(OUT/f'icg_{name}_power.csv'):
            k=r['source'],int(r['slew_ps']),int(r['incremental_wire_ff'])
            assert name not in corners.setdefault(k,{})
            corners[k][name]=r
    assert len(corners)==18 and all(len(v)==8 for v in corners.values())
    return corners


def limits(r,cap=15.,mhz=FULL,copies=1,extra=1.,leakage=1.):
    area=copies*float(r['area_um2'])
    leak=copies*float(r['leak_mw'])*leakage
    dyn=copies*float(r['dynamic_mw'])*extra
    if area>AREA or leak>=cap:
        return None
    freq=min(mhz,FULL*(cap-leak)/dyn)
    rate=freq*copies/int(r['cycles'])
    return dict(mhz=freq,jobs=rate,nj=(leak+dyn*freq/FULL)/rate,area=area,
                mw=leak+dyn*freq/FULL,copies=copies)


def options(records,names,cap,mhz):
    for name in names:
        for copies in (1,2):
            a=limits(records[name],cap,mhz,copies)
            if a:
                yield name,a


def short(corners):
    rows=[]
    for (src,slew,load_ff),records in sorted(corners.items()):
        for mhz in (FULL,200,250):
            for cap in (12,15,18,22,30):
                name,best=max(options(records,CONTROLS,cap,mhz),key=lambda x:x[1]['jobs'])
                for candidate in CANDIDATES:
                    r=records[candidate]
                    cur=limits(r,cap,mhz)
                    needed=int(r['cycles'])*best['jobs']
                    dyn_limit=(cap-float(r['leak_mw']))*FULL/needed
                    rows.append(dict(source=src,slew_ps=slew,load_ff=load_ff,cap_mw=cap,ceiling_mhz=mhz,
                            candidate=candidate,control=name,control_copies=best['copies'],
                            control_mhz=best['mhz'],candidate_mhz=cur['mhz'],
                            control_nj=best['nj'],candidate_nj=cur['nj'],
                            rate=cur['jobs']/best['jobs'],tie_mhz=needed,
                            dynamic_tolerance=dyn_limit/float(r['dynamic_mw'])-1,
                            leakage_margin_mw=cap-float(r['leak_mw'])-needed/FULL*float(r['dynamic_mw'])))
    return rows


@lru_cache(maxsize=None)
def hist():
    return Counter(n for _,_,n in requests())


@lru_cache(maxsize=None)
def count(kind,p):
    fn={'cached':tiled,'rolling2':lambda n,p:tiled(n,p,True),'wave':stripe}[kind]
    cycles=payload=0
    for n,k in hist().items():
        b=fn(n,p)
        cycles+=k*b.cycles
        payload+=k*b.payload_bytes
    return cycles,payload


def finite(kind,bus,point):
    copies=point['copies']
    p=port(bus,point['mhz']/FULL,copies)
    cycles,payload=count(kind,p)
    return cycles/(point['mhz']*copies),payload


def ideal(records,bus,ceiling):
    # Give the controls perfect packing of all causal head-key updates
    # with all lanes busy, no control/drain bubbles and zero-cost traffic.
    # Separately price the optimistic four-query broadcast with traffic.
    useful=sum(k*n*(n+1)//2 for n,k in hist().items())
    opts=list(options(records,CONTROLS,15,ceiling))
    name,point=max(opts,key=lambda x:x[1]['mhz']*x[1]['copies']*(4 if x[0] in FOUR else 2))
    optimistic=115*useful/(point['mhz']*point['copies']*(4 if name in FOUR else 2))
    four,p=max(((d,q) for d,q in opts if (d in FOUR or q['copies']==2)),
               key=lambda x:x[1]['mhz'])
    bound=sum(shared_bound(n,bus,p['mhz']/FULL)[0]*k for n,k in hist().items())/p['mhz']
    return name,point['copies'],optimistic,four,p['copies'],bound


def long(corners):
    rows=[]
    for key,records in sorted(corners.items()):
        src,slew,load_ff=key
        sweep=[(16,FULL,1.,1.)]
        if key==MAIN:
            sweep=[(bus,ceiling,extra,leakage) for bus in (1,2,3,4,8,16,32)
                   for ceiling in (FULL,200,250)
                   for extra,leakage in ((1.,1.),(1.2,1.),(1.4,1.),(1.,1.33))]
        for bus,ceiling,extra,leakage in sweep:
            opts=list(options(records,('cached','rolling2'),15,ceiling))
            control,a=min(opts,key=lambda x:finite(x[0],bus,x[1])[0])
            tiled_us,tiled_bytes=finite(control,bus,a)
            fast,copies,bound,shared,share_copies,shared_us=ideal(records,bus,ceiling)
            for candidate in CANDIDATES:
                b=limits(records[candidate],15,ceiling,extra=extra,leakage=leakage)
                us,payload=finite('wave',bus,b)
                rows.append(dict(source=src,slew_ps=slew,load_ff=load_ff,b_per_6ns=bus,
                    ceiling_mhz=ceiling,candidate=candidate,extra_dynamic=extra,extra_leakage=leakage,
                    candidate_mhz=b['mhz'],candidate_ms=us/1000,candidate_bytes=payload,
                    control=control,copies=a['copies'],control_ms=tiled_us/1000,
                    control_bytes=tiled_bytes,rate=tiled_us/us,
                    ideal_matched_control=fast,ideal_copies=copies,ideal_ms=bound/1000,
                    rate_vs_ideal=bound/us,shared_control=shared,shared_copies=share_copies,
                    shared_ms=shared_us/1000,rate_vs_shared=shared_us/us))
    return rows


if __name__=='__main__':
    data=load()
    for label,rows in (('short',short(data)),('trace',long(data))):
        save(label,rows)
        chosen=[r for r in rows if r['candidate']=='lean4' and r['ceiling_mhz']==FULL and
                r.get('cap_mw',15)==15 and r.get('b_per_6ns',16)==16 and
                r.get('extra_dynamic',1)==r.get('extra_leakage',1)==1]
        print(label,len(chosen),min(r['rate'] for r in chosen),max(r['rate'] for r in chosen))
        print(next(r for r in chosen if (r['source'],r['slew_ps'],r['load_ff'])==MAIN))
