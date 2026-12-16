"""Geometry sensitivity and exact best-order dual work without IO."""
from functools import lru_cache

from cluster_fused import dual_fused
from pipeline_cluster import (CAP, CTRL, D, II, MUX, OUT, TAGS, budget,
                              capacity, divup, fit, inputs, run, write)


def best_order(n,b0,b1):
    """Minimum max lane steps over saturated contiguous two-lane tiles.

    Work backward from n. A tile assigned to lane i consumes the remaining
    endpoint as arithmetic steps. Every tile is full except possibly the
    earliest one. With x,y tiles, let k be inversions (lane 1 before lane 0
    in reverse order). All integer k in [0,x*y] are achievable. Restrict k
    for the earliest tile to be on a lane that can hold the residual.
    """
    assert b1<=b0<=b1+1
    best = None
    for x in range(divup(n,b0)+1):
        y0 = divup(max(0,n-x*b0),b1)
        for y in (y0,y0+1):
            excess = x*b0+y*b1-n
            if excess>=b0:
                continue
            a = x*n-b0*x*(x-1)//2
            b = y*n-b1*y*(y-1)//2-b0*x*y
            # Ending with lane 0 forces at least y inversions. Ending
            # with lane 1 caps inversions at x*(y-1).
            for lane,(lo,hi) in enumerate(((y,x*y),(0,x*(y-1)))):
                if (x,y)[lane]==0 or excess>=(b0,b1)[lane]:
                    continue
                cut = (a-b)//(b0+b1)
                for k in (min(hi,max(lo,cut)),min(hi,max(lo,cut+1))):
                    candidate = (max(a-b1*k,b+b0*k),x,y,k,lane)
                    if best is None or candidate<best:
                        best = candidate
    assert best and best[0]>=n
    return best


@lru_cache(None)
def dual_data(w,c):
    rows = []
    for r in inputs():
        n = r['tokens']
        floor = II[w]*best_order(n,c-c//2,c//2)[0]
        equal = II[w]*best_order(n,c-c//2,c-c//2)[0]
        d = dual_fused(n,w,c)
        assert floor<=d['dual_kernel']<=d['dual']
        rows.append(dict(dual=d['dual'],fixed_order_kernel=d['dual_kernel'],
                         best_order_kernel=floor,larger_equal_kernel=equal))
    return rows


@lru_cache(None)
def projected(w,c):
    return [run(r['tokens'],w,c) for r in inputs()]


def main():
    summary = []
    raw = []
    for w in II:
        for permille,delta in [(j,0) for j in (0,5,10,20,50)]+[(10,j) for j in (1,2,3,4,5,6)]:
            control = CAP*permille//1000
            c = capacity(w,control)-delta
            b = fit(w,0,control)
            hw = budget(w,c,control)
            swap = hw+32*w*MUX*c
            geo = dict(lanes=w,control_pct=permille/10,loss=delta,columns=c,dual_columns=b,
                       area_mm2=hw/1e9,swap_area_mm2=swap/1e9,swap_fits=int(swap<=CAP),
                       extra_um2_col=(CAP-hw)/c/1000)
            combo = list(zip(inputs(),projected(w,c),dual_data(w,b)))
            if control==CTRL and not delta:
                raw.extend(dict(**r,**geo,cycles=p['cycles'],**d)
                           for r,p,d in combo)
            for tag in TAGS:
                count = sum(r[tag] for r,p,d in combo)
                clocks = sum(r[tag]*p['cycles'] for r,p,d in combo)
                steps = sum(r[tag]*p['slots'] for r,p,d in combo)
                vals = {}
                for index in combo[0][2]:
                    total = sum(r[tag]*d[index] for r,p,d in combo)
                    vals[index+'_ms'] = 5e-6*total/count
                    vals[index+'_saved_pct'] = 100*(1-clocks/total)
                base = sum(r[tag]*d['dual'] for r,p,d in combo)
                summary.append(dict(trace=tag,requests=count,**geo,**vals,
                      pipeline_ms=5e-6*clocks/count,
                      extra_clocks_per_slot=(base-clocks)/steps,
                      extra_clocks_per_wave=(base-clocks)/sum(r[tag]*p['waves'] for r,p,d in combo),
                      one_extra_clock_saved_pct=100*(1-(clocks+steps)/base),
                      two_extra_clocks_saved_pct=100*(1-(clocks+2*steps)/base),
                      break_even_ns=5*base/clocks,power_headroom_pct=100*(base/clocks-1)))
            print(w,c,b,round(summary[-1]['dual_saved_pct'],4),
                  round(summary[-1]['best_order_kernel_saved_pct'],4),flush=True)
        projected.cache_clear()
        dual_data.cache_clear()
    write(OUT/'pipeline_sensitivity.csv',summary)
    write(OUT/'pipeline_bounds.csv',raw)


if __name__=='__main__':
    main()
