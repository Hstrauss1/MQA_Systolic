"""Stress the N8 power extrapolation with active clock windows on both sides."""
from functools import lru_cache
from math import isclose
from clocked_budget import FULL, OUT, load, read, hist, count, port, save, AREA

NAMES=('lean4','cached','rolling2','rolling')
WIDTH={'cached':2,'rolling2':2,'rolling':4}
CAP=15.


def phases():
    data={}
    power=load()
    for name in NAMES:
        for r in read(OUT/f'phase_{name}.csv'):
            src=r['source']
            val=float(r['dynamic_pj'])
            assert isclose(val,sum(float(r[x+'_pj']) for x in ('logic','register','ram')))
            assert int(r['cycles'])==int(r['end'])-int(r['start'])>0
            if r['phase']=='whole':
                ref=power[src,30,0][name]
                assert int(r['cycles'])==int(ref['cycles'])
                assert isclose(val*FULL/1000,float(ref['dynamic_mw']))
                assert int(r['ram_pulses'])==int(ref['reads'])+int(ref['writes'])
            if name in WIDTH and r['phase']=='dense':
                slots,rem=divmod(int(r['cycles']),115)
                # 32 K and V words shared, 32 Q plus 64 read and 64 write U per column.
                assert rem==0 and int(r['ram_pulses'])==slots*(64+160*WIDTH[name])
            p=data.setdefault(src,{}).setdefault(name,{})
            assert r['phase'] not in p
            p[r['phase']]=val
    assert set(data)=={'reuse','baseline'}
    return data


def profiles(p):
    whole={d:v['whole'] for d,v in p.items()}
    busy={d:v['dense'] for d,v in p.items()}
    yield 'whole',whole
    # A full off-diagonal page loads eight KV rows, issues 32 visits and
    # pays 152 extra clocks after the last slot. Charge all 1176 core clocks
    # as occupied, even in the pipeline fill and drain. Give tiled designs
    # free refill energy, no KV transfer bubbles and perfect causal packing.
    for phase in ('dense','late'):
        page=(256*p['lean4']['fill']+1176*p['lean4'][phase])/1432
        tail=(256*p['lean4']['fill']+1024*p['lean4'][phase]+152*p['lean4']['drain'])/1432
        yield 'drain_'+phase,dict(busy,lean4=tail)
        yield 'page_'+phase,dict(busy,lean4=page)
        yield 'steady_'+phase,dict(busy,lean4=p['lean4'][phase])
        # Deliberately asymmetric extrapolation to expose dependence on
        # the controls' (unmeasured) long-prompt activity.
        yield 'only_wave_'+phase,dict(whole,lean4=page)


@lru_cache(maxsize=1)
def workload():
    h=hist()
    assert sum(h.values())==28185
    useful=sum(k*n*(n+1)//2 for n,k in h.items())
    p=port(16,1.,1)
    return useful,count('wave',p)[0],{d:count(d,p)[0] for d in ('cached','rolling2')}


def evaluate(src,profile,pj,costs,area_cap):
    useful,wave_cycles,tiled=workload()
    def point(d,copies=1):
        leak,area=costs[d]
        if copies*area>area_cap+1e-6 or copies*leak>=CAP:
            return 0.
        return min(FULL,1000*(CAP/copies-leak)/pj[d])
    mhz=point('lean4')
    if mhz<=0:
        raise ValueError('wave infeasible at this area or leakage')
    wave_us=wave_cycles/mhz
    # Perfect packing has no memory limit and is a lower time bound.
    ideal_us,engine,copies,freq=min(
        (115*useful/(WIDTH[d]*c*f),d,c,f)
        for d in WIDTH for c in (1,2) if (f:=point(d,c))>0)
    # Finite comparisons below use single tiles only. At the link's full
    # rate a single engine always reaches its native beat limit.
    finite_us,finite_name=min((tiled[d]/point(d),d) for d in tiled if point(d)>0)
    four=point('rolling')
    return dict(source=src,profile=profile,lean4_pj=pj['lean4'],cached_pj=pj['cached'],
                rolling2_pj=pj['rolling2'],rolling_pj=pj['rolling'],lean4_mhz=mhz,
                control=engine,copies=copies,control_mhz=freq,lean4_ms=wave_us/1000,
                ideal_ms=ideal_us/1000,rate_vs_perfect=ideal_us/wave_us,
                rate_vs_perfect_four=(115*useful/(4*four*wave_us) if four else ''),
                finite_control=finite_name,rate_vs_finite=finite_us/wave_us)


def run(physical=None):
    power=load()
    profiles_by_src=phases()
    for src,p in sorted(profiles_by_src.items()):
        if physical is None:
            costs={d:(float(r['leak_mw']),float(r['area_um2'])) for d,r in power[src,30,0].items()}
            area_cap=AREA
        else:
            costs={d:(1000*float(physical['cg_'+d]['leakage_w']),
                      float(physical['cg_'+d]['area_um2'])) for d in NAMES}
            area_cap=2*costs['cached'][1]
        for label,pj in profiles(p):
            yield evaluate(src,label,pj,costs,area_cap)


if __name__=='__main__':
    rows=list(run())
    save('dense',rows)
    for r in rows:
        print(r['source'],r['profile'],r['control'],round(r['lean4_mhz'],2),
              *(round(r[x],4) for x in ('rate_vs_perfect','rate_vs_perfect_four','rate_vs_finite')))
