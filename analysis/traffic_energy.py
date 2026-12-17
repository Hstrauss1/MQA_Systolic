"""Joint 15 mW sensitivity to energy per payload bit outside the tile."""
from functools import lru_cache
from math import isclose
import re
from clocked_budget import MAIN,FULL,AREA,OUT,load,save,shared_bound,port,count,hist
from dense_power import WIDTH,CAP,workload,phases,profiles

# Sweep a price. These are assumptions, not measured memory technologies.
COST=(0,.01,.025,.05,.1,.2,.25,.5,1.,2.,4.,8.,16.)
# Pinned fakeram45_32x64.lib. One 256-byte Q, two 256-byte U banks.
SRAM_AREA=2285.32
SRAM_LEAK=78524.9e-6


@lru_cache(maxsize=None)
def traffic_at(rows):
    # Optimistic persistent prefix of eight keys with a free bypass.
    total=0
    for n,k in hist().items():
        repeats=max(0,(n-8+rows-1)//rows)
        kv=min(n,8)+repeats*(n-8)-rows*repeats*(repeats-1)//2
        total+=k*(512*kv+776*n)
    return total


@lru_cache(maxsize=1)
def traffic():
    useful,cycles,_=workload()
    wave_bytes=count('wave',port(16,1,1))[1]
    pair_bytes=quad_bytes=0
    for n,k in hist().items():
        # C2 streams with six persistent entries and two alternated banks.
        # Relax to eight persistent entries and free bypass on each prefix.
        tiles=(n+1)//2
        long=max(0,tiles-4)
        keys=min(8,n)+long*(n-8-(long-1))
        pair_bytes+=k*(keys*512+776*n)
        quad_bytes+=k*(shared_bound(n,16,1.)[1]*512+776*n)
    assert wave_bytes<quad_bytes<pair_bytes<=count('rolling2',port(16,1,1))[1]
    assert quad_bytes==traffic_at(4) and pair_bytes==traffic_at(2)
    return useful,cycles,wave_bytes,pair_bytes,quad_bytes


def time_us(cycles,pj,leak,volume,bit):
    # cycles is elapsed cycles here. pj and leak cover all live copies.
    # (pJ per cycle * cycles + pJ per bit * bits) / mW gives ns.
    assert leak<CAP
    return max(cycles/FULL,(cycles*pj+8*volume*bit)/(1000*(CAP-leak)),volume/(16*FULL))


def compare(records,pj,bit,parity):
    useful,cycles,wave_bytes,pair_bytes,quad_bytes=traffic()
    wave=time_us(cycles,pj['lean4'],float(records['lean4']['leak_mw']),wave_bytes,bit)
    opts=[]
    for design,width in WIDTH.items():
        for c in (1,2):
            r=records[design]
            if c*float(r['area_um2'])>AREA:
                continue
            # Two C2 tiles get one shared KV stream, with steering free.
            # The parity experiment gives even one C2 tile the same byte
            # count as the eight-query schedule at no extra area or energy.
            vol=wave_bytes if parity else (pair_bytes if c*width==2 else quad_bytes)
            clocks=115*useful/(width*c)
            time=time_us(clocks,c*pj[design],c*float(r['leak_mw']),vol,bit)
            opts.append((time,design,c,vol))
    ref,d,c,vol=min(opts)
    return dict(pj_bit=bit,traffic='equal' if parity else 'native',control=d,copies=c,
                lean4_bytes=wave_bytes,control_bytes=vol,lean4_ms=wave/1000,ideal_ms=ref/1000,
                lean4_mhz=cycles/wave,rate=ref/wave)


def crossover(records,pj):
    # First crossing in this finite sweep. No assumption about behavior
    # for costs above the search interval or for a different memory schedule.
    ratio=lambda x:compare(records,pj,x,False)['rate']
    if ratio(0)>=1:
        return 0.
    for a,b in zip(COST,COST[1:]):
        if ratio(a)<1<=ratio(b):
            for _ in range(50):
                mid=(a+b)/2
                if ratio(mid)<1:
                    a=mid
                else:
                    b=mid
            assert isclose(ratio(b),1,rel_tol=1e-9)
            return b
    return ''


def run():
    corners=load()
    for src,p in sorted(phases().items()):
        records=corners[src,30,0]
        for label,pj in profiles(p):
            root=crossover(records,pj)
            for parity in (False,True):
                for bit in COST:
                    result=compare(records,pj,bit,parity)
                    yield dict(source=src,profile=label,first_tie_native_pj_bit=root,**result)


def expanded():
    path=OUT.parent/'asic/platform/lib/fakeram45_32x64.lib'
    if path.exists():
        lib=path.read_text()
        assert isclose(float(re.search(r'(?m)^\s*cell_leakage_power\s*:\s*([0-9.]+)',lib)[1])*1e-6,SRAM_LEAK)
        assert float(re.search(r'(?m)^\s*area\s*:\s*([0-9.]+)',lib)[1])==SRAM_AREA
    useful,cycles,wave_bytes,_,_=traffic()
    power=load()
    for src,p in sorted(phases().items()):
        records=power[src,30,0]
        for label,pj in profiles(p):
            for bit in COST:
                wave=time_us(cycles,pj['lean4'],float(records['lean4']['leak_mw']),wave_bytes,bit)
                opts=[]
                for d,w in WIDTH.items():
                    for c in (1,2):
                        base=c*float(records[d]['area_um2'])
                        extra=int((AREA-base)//(3*SRAM_AREA))
                        for n in range(extra+1):
                            # Optimistic sharing between columns and copies.
                            # Only static storage costs. Free steering, additional
                            # m,l state, bank gates and refill activity.
                            live=c*w+n
                            leak=c*float(records[d]['leak_mw'])+n*3*SRAM_LEAK
                            vol=traffic_at(live)
                            t=time_us(115*useful/(w*c),pj[d]*c,leak,vol,bit)
                            opts.append((t,d,c,live,base+3*n*SRAM_AREA,leak,vol))
                best,d,c,live,area,leak,vol=min(opts)
                eight=min(t for t,_,_,s,*_ in opts if s==8)
                assert best<=eight
                assert best/wave<=compare(records,pj,bit,False)['rate']+1e-9
                yield dict(source=src,profile=label,pj_bit=bit,control=d,copies=c,live_queries=live,
                           control_area=area,control_leak_mw=leak,control_bytes=vol,lean4_ms=wave/1000,
                           control_ms=best/1000,rate_vs_eight=eight/wave,rate_vs_best=best/wave)


if __name__=='__main__':
    rows=list(run())
    save('traffic',rows)
    save('expanded',list(expanded()))
    print(traffic())
    for r in rows:
        if r['source']==MAIN[0] and r['pj_bit'] in (0,.25,.5,1,2) and r['profile'] in ('drain_late','page_late'):
            print(r['profile'],r['traffic'],r['pj_bit'],r['control'],round(r['rate'],4),r['first_tie_native_pj_bit'])
