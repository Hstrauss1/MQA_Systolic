"""Full Azure length replay and matched sensitivity for the paired wave."""
from collections import defaultdict
from gap_wave import (OUT, TRACE, II, designs, read, write, direct, ring, divup,
                      cold, starts, window, staged)


def replay():
    data=[]
    stats={w:designs(w) for w in II}
    base = {(int(r['tokens']),int(r['lanes'])):r for r in read(TRACE/'sram_per_length_512_0.csv')}
    for rec in read(TRACE/'lengths.csv'):
        n=int(rec['tokens'])
        for w in II:
            d=stats[w]
            p=d['paired'][0]
            b=d['cached'][0]
            a=base[n,w]
            row=dict(tokens=n,lanes=w,code=int(rec['code']),conv=int(rec['conv']),
                     linked=int(a['linked_cycles']),serial=int(a['tiled_cycles']),
                     original=int(a['cached_cycles']),ring=ring(w,n,d['ring'][0])['cycles'],
                     cold=cold(n),matched=direct(w,n,p)['cycles'],
                     cache=direct(w,n,b)['cycles'],
                     floor=sum(range(n,0,-b))*II[w],
                     plain=direct(w,n,p,True)['cycles'])
            full=direct(w,n,p,True,True)
            row.update(paired=full['cycles'],paired_steps=full['slots'],pairs=full['pairs'],
                       staged=full['staged'],blocks=divup(n,p),peak=n*512+(p*8192 if full['staged'] else 0),
                       paired_bytes=full['bytes'],linked_bytes=int(a['linked_bytes']))
            for lost in (1,2,4,8,16):
                row[f'less{lost}']=direct(w,n,p-lost,True,True)['cycles']
            data.append(row)
    return data


def summary(data):
    summaries=[]
    for tag in ('code','conv','pooled'):
        def freq(r):
            return r['code']+r['conv'] if tag=='pooled' else r[tag]
        by_width={w:[r for r in data if r['lanes']==w and freq(r)] for w in II}
        def total(w,field):
            return sum(r[field]*freq(r) for r in by_width[w])
        best=min(II,key=lambda w:total(w,'cache'))
        ideal=min(II,key=lambda w:total(w,'floor'))
        for w in II:
            count=sum(map(freq,by_width[w]))
            gap=total(best,'cache')-total(w,'paired')
            result=dict(trace=tag,lanes=w,requests=count,fastest_broadcast=best,
                        fastest_bound=ideal,matched_wins=sum(freq(r) for r in by_width[w]
                            if r['paired']<r['cache']),
                        best_wins=sum(freq(r) for r,b in zip(by_width[w],by_width[best])
                            if r['paired']<b['cache']),
                        vs_best_pct=100*gap/total(best,'cache'),
                        vs_matched_pct=100*(1-total(w,'paired')/total(w,'cache')),
                        vs_best_floor_pct=100*(1-total(w,'paired')/total(ideal,'floor')),
                        added_pct=100*gap/total(w,'paired'),
                        gap_clocks_per_block=gap/total(w,'blocks'),
                        gap_clocks_per_pair=gap/total(w,'pairs'),
                        gap_clocks_per_step=gap/total(w,'paired_steps'),
                        linked_MB=total(w,'linked_bytes')/count/1e6,
                        paired_MB=total(w,'paired_bytes')/count/1e6)
            for field in ('linked','serial','original','ring','matched','cache','floor','plain',
                          'paired','less1','less2','less4','less8','less16'):
                result[field+'_ms']=total(w,field)*5e-6/count
            summaries.append(result)
    return summaries


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    areas=[dict(lanes=w,mode=k,cols=c,area_mm2=a) for w in II for k,(c,a) in designs(w).items()]
    write(OUT/'areas.csv',areas)
    rows=replay()
    write(OUT/'lengths.csv',rows)
    complete=summary(rows)
    write(OUT/'summary.csv',complete)
    for r in complete:
        print(r['trace'],r['lanes'],*[round(r[k],5) for k in ('cache_ms','paired_ms',
              'vs_best_pct','added_pct','gap_clocks_per_block','gap_clocks_per_step')])
