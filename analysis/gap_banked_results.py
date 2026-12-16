"""Compare the original linked wavefront with and without shared KV banks."""
from gap_banked import OUT, ASIC, ROOT, INTERVAL, CAP, costs, geometry, histogram, read, write
from gap_wave import direct
from gap_dual import dual
from real_attention import schedule,percentile
from experiment_linked import replay_linked


def floor(n,w,c):
    """Relaxed lower bound for original fixed-depth spill, integer cycles."""
    p=(n+c-1)//c
    packets=n*p-c*p*(p-1)//2
    # Disjoint terms: unoverlapped array cycles and serialized KV loading,
    # including 14 launch clocks and 40 return clocks per invocation.
    install=n*(128//w)
    compute=(packets+(c-1)*p)*INTERVAL[w]
    # Payload traffic at burst bandwidth, ignoring row opens and stalls.
    s=max(0,(n-504-1)//c)
    spills=s*(n-504)-c*s*(s+1)//2
    traffic=512*n+8192*(packets+n)+33280*spills
    return install+max(compute+n+54*p,(traffic+511)//512)


def area_table(cfg):
    return [geometry(cfg,w,h,pct,k) for pct in (0,1)
            for w in INTERVAL for h in (1,2,4,8,16,32)
            for k in ('dff','bank','free','cached','dual')]


def baseline(cfg,inputs):
    historical={(int(r['tokens']),int(r['lanes'])):int(r['cycles'])
                for r in read(ROOT/'results/real/sram_linked_512_0.csv')}
    rows=[]
    for w,ii in INTERVAL.items():
        cols={k:geometry(cfg,w,32,1,k)['cols'] for k in ('dff','bank','free','cached','dual')}
        for x in inputs:
            n=x['tokens']
            ca=cols['cached']
            b=cols['bank']
            result=dict(**x,pooled=x['code']+x['conv'],lanes=w,bank_cols=b,cache_cols=ca,
                        historical_dff=historical[n,w],
                        dff_floor=floor(n,w,cols['dff']),bank_floor=floor(n,w,b),
                        free_floor=floor(n,w,cols['free']),
                        blocked=schedule(n,w,512,'cached',geometry=(ca,ii))['cycles'],
                        rolling=direct(w,n,ca)['cycles'],
                        dual=dual(n,w,cols['dual']//2)[0])
            rows.append(result)
    return rows


def weighted(rows):
    summaries=[]
    for tag in ('code','conv','pooled'):
        for w in INTERVAL:
            part=[r for r in rows if int(r['lanes'])==w]
            count=sum(int(r[tag]) for r in part)
            fields=['historical_dff','dff_floor','bank_floor','free_floor','blocked','rolling','dual']
            fields.extend(k for k in ('bank','dff') if k in rows[0])
            values={k:sum(int(r[k])*int(r[tag]) for r in part) for k in fields}
            out=dict(trace=tag,lanes=w,requests=count)
            out.update({k+'_ms':v/count*5e-6 for k,v in values.items()})
            if 'bank' in values:
                for k in ('blocked','rolling','dual'):
                    out[k+'_wins_for_bank']=sum(int(r[tag]) for r in part if int(r['bank'])<int(r[k]))
                    out[k+'_required_period_ns']=5*values[k]/values['bank']
                    out[k+'_required_saving_pct']=100*(1-values[k]/values['bank'])
                if 'dff' in values:
                    out['bank_saving_pct']=100*(1-values['bank']/values['dff'])
                out['mean_MB']=sum(int(r['bytes'])*int(r[tag]) for r in part)/count/1e6
            summaries.append(out)
    return summaries


def thresholds(cfg,inputs,summaries):
    """Scan all legal integer widths. Do not assume monotonicity at tails."""
    result=[]
    for w in INTERVAL:
        maxc=geometry(cfg,w,32,1,'free')['cols']
        totals={'code':[],'conv':[],'pooled':[]}
        counts=[sum(r[tag] for r in inputs) for tag in ('code','conv')]
        for c in range(1,2*maxc+1):
            a=b=0
            for r in inputs:
                f=floor(r['tokens'],w,c)
                a+=f*r['code']
                b+=f*r['conv']
            totals['code'].append(a*5e-6/counts[0])
            totals['conv'].append(b*5e-6/counts[1])
            totals['pooled'].append((a+b)*5e-6/sum(counts))
        for tag,series in totals.items():
            best=min(series[:maxc])
            out=dict(trace=tag,lanes=w,max_free_cols=maxc,best_free_cols=1+series.index(best),
                     best_free_ms=best)
            for field in ('blocked','rolling','dual'):
                target=min(r[field+'_ms'] for r in summaries if r['trace']==tag)
                needed=next((i for i,y in enumerate(series,1) if y<=target),None)
                out[field+'_best_ms']=target
                out[field+'_need_at_least']=needed
                if needed:
                    cell_area=32*(cfg[f'edge{w}']+(needed-1)*cfg[f'link{w}'])
                    out[field+'_min_free_area_mm2']=cell_area/1e9
            result.append(out)
    return result


def prepare():
    cfg=costs()
    inputs=histogram()
    write(OUT/'banked_area.csv',area_table(cfg))
    rows=baseline(cfg,inputs)
    write(OUT/'banked_baselines.csv',rows)
    write(OUT/'banked_limits.csv',thresholds(cfg,inputs,weighted(rows)))


def samples():
    """Exact matched DFF control at the previous 18 Azure quantile lengths."""
    cfg=costs()
    inputs=histogram()
    rows=[]
    for tag in ('code','conv'):
        dist=[(r['tokens'],r[tag]) for r in inputs if r[tag]]
        for p in (5,10,25,50,75,90,95,99,100):
            n=percentile(dist,p/100)
            for w,ii in INTERVAL.items():
                g=geometry(cfg,w,32,1,'dff')
                r=replay_linked((580,w,g['cols'],g['area_mm2'],n,512,0,ii))
                rows.append(dict(trace=tag,quantile=p,tokens=n,lanes=w,dff_cols=g['cols'],
                                 dff_cycles=r['cycles'],dff_bytes=r['dram_bytes']))
    write(OUT/'banked_dff_samples.csv',rows)


def finish():
    rows=read(OUT/'banked_baselines.csv')
    for kind in ('bank','dff'):
        path=OUT/f'banked_{kind}_1.csv'
        if kind=='dff' and not path.exists():
            continue
        data={(r['tokens'],r['lanes']):r for r in read(path)}
        assert len(data)==len(rows)==8238
        for row in rows:
            r=data.pop((row['tokens'],row['lanes']))
            row[kind]=int(r['cycles'])
            assert row[kind]>=int(row[kind+'_floor'])
            if kind=='bank':
                row['bytes']=int(r['dram_bytes'])
                assert r['cols']==row['bank_cols']
        assert not data
    write(OUT/'banked_lengths.csv',rows)
    summary=weighted(rows)
    write(OUT/'banked_summary.csv',summary)
    if (OUT/'banked_dff_samples.csv').exists():
        cases=read(OUT/'banked_dff_samples.csv')
        lookup={(r['tokens'],r['lanes']):r for r in rows}
        for r in cases:
            base=lookup[r['tokens'],r['lanes']]
            r.update(bank_cols=base['bank_cols'],bank_cycles=base['bank'],bank_bytes=base['bytes'],
                     percent_saved=100*(1-base['bank']/int(r['dff_cycles'])))
        write(OUT/'banked_paired_samples.csv',cases)
    for r in summary:
        print(r['trace'],r['lanes'],*[round(r[k],5) for k in ('bank_ms','blocked_ms','rolling_ms','dual_ms')])


if __name__=='__main__':
    import sys
    if '--samples' in sys.argv:
        samples()
        raise SystemExit
    if '--finish' not in sys.argv:
        prepare()
    if '--prepare' not in sys.argv:
        finish()
