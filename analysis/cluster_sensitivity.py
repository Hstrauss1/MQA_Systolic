"""Holding each design fixed for the entire trace, bracket narrow wins."""
from functools import lru_cache

from cluster_trace import (OUT, TAGS, II, CAP, CTRL, SIZES, costs, inputs,
                           geometry, area, fit, pair_time, run_dual, write)


@lru_cache(None)
def totals(w,c,paired,variant='normal'):
    acc = dict.fromkeys(TAGS,0)
    for r in inputs():
        n = r['tokens']
        if paired:
            p = pair_time(n,w,c,variant!='unstaged')
            cycles = p['paired' if variant!='padded' else 'padded_pair']
        else:
            cycles = run_dual(n,w,c,variant!='padded')['dual']
        for tag in TAGS:
            acc[tag] += r[tag]*cycles
    return acc


def scenarios(w,k):
    geo = geometry(w,k)
    c,b = geo['columns'],geo['dual_columns']
    for reserve in (0,5,10,20,50):
        ctrl = CAP*reserve//1000
        yield 'control',ctrl,fit(w,k,ctrl),fit(w,0,ctrl)
    for loss in (1,2):
        yield 'pair_loss',CTRL,c-loss,b
        yield 'dual_loss',CTRL,c,b-loss
    yield 'full_groups',CTRL,c-c%k,b
    yield 'equal_dual',CTRL,c,b-b%2
    yield 'padded',CTRL,c,b
    yield 'unstaged',CTRL,c,b
    yield 'matched_columns',CTRL,c,c
    # Sensitivity to selector cost or other savings. This is explicitly
    # counterfactual where additional columns would exceed the budget.
    yield 'extra_pair_col',CTRL,c+1,b


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows = []
    for w in II:
        for k in SIZES:
            for case,ctrl,c,b in scenarios(w,k):
                variant = case if case in ('padded','unstaged') else 'normal'
                p = totals(w,c,True,variant)
                d = totals(w,b,False,'padded' if variant=='padded' else 'normal')
                pe,src,relay = costs(w)
                for tag in TAGS:
                    n = sum(r[tag] for r in inputs())
                    diff = d[tag]-p[tag]
                    rows.append(dict(trace=tag,requests=n,case=case,lanes=w,k=k,
                            reserve_pct=100*ctrl/CAP,columns=c,dual_columns=b,
                            area_mm2=area(w,c,k,ctrl)/1e9,dual_area_mm2=area(w,b,0,ctrl)/1e9,
                            fits=int(max(area(w,c,k,ctrl),area(w,b,0,ctrl))<=CAP),
                            extra_um2_per_col=(CAP-area(w,c,k,ctrl))/c/1000,
                            max_link_plus_selector_um2=((CAP-ctrl-src)/c-pe)/1000,
                            paired_ms=5e-6*p[tag]/n,dual_ms=5e-6*d[tag]/n,
                            saved_pct=100*diff/d[tag],power_headroom_pct=100*diff/p[tag],
                            break_even_ns=5*d[tag]/p[tag]))
            print('completed sensitivity',w,k,flush=True)
    write(OUT/'trace_sensitivity.csv',rows)


if __name__=='__main__':
    main()
