"""Audit original fixed-depth linked prefill at the banked column counts."""
from gap_banked import ASIC,CAP,INTERVAL,OUT,costs,geometry,histogram,read
from gap_banked_results import floor


def main():
    cfg=costs()
    assert cfg['bank4']==6170364 and cfg['bank8']==12340728
    for r in read(OUT/'banked_area.csv'):
        c,h,w,reserve=(int(r[k]) for k in ('cols','heads','lanes','reserve_pct'))
        if r['kind'] not in ('bank','dff','free'):
            continue
        def used(count):
            sites=h*(cfg[f'edge{w}']+(count-1)*cfg[f'link{w}'])
            return sites+count*round(float(r['shared_kv_um2'])*1000)+CAP*reserve//100
        assert used(c)<=CAP<used(c+1)
    observed=set()
    for r in read(ASIC/'banked_checks.csv'):
        if int(r['stalls']):
            continue
        w,n,c=(int(r[k]) for k in ('lanes','tokens','cols'))
        observed.add(w)
        assert int(r['load_cycles'])==128*n//w
        assert int(r['compute_cycles'])==INTERVAL[w]*sum(k+c-1 for k in range(n,0,-c))
    assert observed=={4,8}
    inputs=histogram()
    rows=read(OUT/'banked_lengths.csv')
    assert len(rows)==2*len(inputs)==8238
    for w in INTERVAL:
        c=geometry(cfg,w,32,1,'bank')['cols']
        subset=[r for r in rows if int(r['lanes'])==w]
        for r,x in zip(subset,inputs,strict=True):
            n=x['tokens']
            assert all(int(r[k])==v for k,v in x.items())
            packets=sum(range(n,0,-c))
            spills=sum(max(0,m-504) for m in range(n-c,0,-c))
            expected=512*n+8192*(packets+n)+33280*spills
            assert int(r['bytes'])==expected
            assert int(r['bank'])>=floor(n,w,c)
        for rec in read(OUT/'banked_summary.csv'):
            if int(rec['lanes'])!=w:
                continue
            tag=rec['trace']
            count=sum(int(r[tag]) for r in subset)
            assert count=={'code':8819,'conv':19366,'pooled':28185}[tag]
            for field in ('bank','blocked','rolling','dual'):
                total=sum(int(r[tag])*int(r[field]) for r in subset)
                assert abs(total/count/200000-float(rec[field+'_ms']))<1e-10
    samples=read(OUT/'banked_paired_samples.csv')
    assert len(samples)==36
    for r in samples:
        assert int(r['bank_cols'])>int(r['dff_cols'])
        assert int(r['bank_bytes'])<=int(r['dff_bytes'])
    print('PASS: 8238 linked jobs, 36 matched samples, all geometry and mean checks')


if __name__=='__main__':
    main()
