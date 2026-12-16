"""Delivered bandwidth sensitivity with separate service of Q, KV and final U."""
import csv
from wave_scale import OUT
from experiment_width import write


def service(r,rate,page_cost):
    """Fluid service for a shared port, two heads, four words/stream.

    Shift serialized external times by the excess beyond native bus limits.
    Overlap between issue and Q filling is min(Q row time, issue interval).
    K and V share a 16-byte beat. Q has a 16-byte beat. The output trailer
    is 16 bytes after/before 32 beats of 32 bytes. The cached control gets
    a single initial KV page, wherever the stream charges a cost per page.
    """
    assert rate>0 and int(r['heads'])==2
    step=128//int(r['contexts'])
    n,pad,groups,kv,pages,jobs=[int(r[k]) for k in
                               ('tokens','padded','groups','kv_rows','pages','requests')]
    fill=max(32,512/rate)
    output=max(1,16/rate)+32*max(1,32/rate)
    a=int(r['cached'])+n*(2*(fill-32)+output-33)+jobs*page_cost
    b=(int(r['compute'])+fill*(pad+kv)+pad*output
       -(pad-groups)*min(step,fill)+pages*page_cost)
    return a,b


def cross(r,cost):
    lo,hi=.001,32
    if service(r,hi,cost)[0]<=service(r,hi,cost)[1]:
        return None
    if service(r,lo,cost)[0]>=service(r,lo,cost)[1]:
        return 0.
    for i in range(60):
        mid=.5*(lo+hi)
        a,b=service(r,mid,cost)
        if a>b:
            hi=mid
        else:
            lo=mid
    return hi


def sweep():
    out=[]
    with (OUT/'scale.csv').open() as f:
        for r in csv.DictReader(f):
            if r['barrier']!='0' or not int(r['cap']):
                continue
            assert service(r,32,0)==(int(r['cached']),int(r['qstream_cycles']))
            for cost in (0,40,200):
                point=cross(r,cost)
                if point:
                    x,y=service(r,point,cost)
                    assert abs(x/y-1)<1e-10
                for rate in (.25,.5,1,2,4,8,16,32):
                    a,b=service(r,rate,cost)
                    out.append(dict(trace=r['trace'],cap=r['cap'],contexts=r['contexts'],
                        lanes=r['lanes'],cost_per_kv_page=cost,bytes_cycle=rate,
                        cached_clocks=a,wave_clocks=b,cached_over_wave=a/b,
                        tie_bytes_cycle=point if point is not None else 'no_win',
                        payload_bytes=r['payload_bytes'],
                        cached_bytes=2064*int(r['tokens'])))
    return out


if __name__=='__main__':
    rows=sweep()
    write(OUT/'wave_bandwidth.csv',rows)
    for r in rows:
        if r['cost_per_kv_page']==40 and r['trace']=='pooled' and r['bytes_cycle']==1:
            print(r['cap'],r['contexts'],r['tie_bytes_cycle'],r['cached_over_wave'])
