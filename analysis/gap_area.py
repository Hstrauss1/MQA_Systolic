"""Parameterized cached PE and shared relay cost sensitivity at 580 mm^2."""
import argparse
from functools import lru_cache
from gap_wave import CAP,H,ROOT,OUT,II,TRACE,read,write,direct
from gap_dual import dual

@lru_cache(None)
def geom(w,pe,relay,control=0):
    # PE cost per head. The KV source and relay span all heads.
    kv=round(float(read(ROOT/f'results/linked/kv{w}_estimate.csv')[0]['area_um2'])*1000)
    u=H*round(pe*1000)
    d=round(relay*1000)
    ctrl=round(control*1000)
    def fit(multiple,base,increment):
        n=(CAP-ctrl-base)//increment//multiple*multiple
        used=ctrl+base+n*increment
        assert 1<n and used<=CAP<used+increment*multiple
        return n,used/1e9
    return dict(cache=fit(1,2*kv,u),dual=fit(2,4*kv,u),
                # One more shared relay primes alternate parity tiles.
                pair=fit(1,4*kv,u+d))


def run(rows,w,pe,relay,control):
    hardware=geom(w,pe,relay,control)
    ca,du,pa=[hardware[k][0] for k in ('cache','dual','pair')]
    for r in rows:
        n=int(r['tokens'])
        b=direct(w,n,ca)
        d,lower=dual(n,w,du//2)
        p=direct(w,n,pa,True,True)
        z=direct(w,n,pa,True,True,20)
        values=dict(tokens=n,lanes=w,code=int(r['code']),conv=int(r['conv']),
                    pooled=int(r['code'])+int(r['conv']),cache=b['cycles'],dual=d,dual_floor=lower,
                    paired=p['cycles'],skew=z['cycles'],steps=p['slots'],blocks=(n+pa-1)//pa,
                    pairs=p['pairs'],staged=p['staged'])
        for lost in (1,2,4,8):
            values['lose'+str(lost)]=direct(w,n,pa-lost,True,True,20)['cycles']
        yield values


def summary(rows,params,control):
    result=[]
    for tag in ('code','conv','pooled'):
        choices={w:[r for r in rows if r['lanes']==w and r[tag]] for w in params}
        def total(w,name):
            return sum(r[tag]*r[name] for r in choices[w])
        count=sum(r[tag] for r in choices[4])
        ca=min(params,key=lambda w:total(w,'cache'))
        du=min(params,key=lambda w:total(w,'dual'))
        for w,(pe,relay) in params.items():
            hw=geom(w,pe,relay,control)
            fixed=dict(trace=tag,requests=count,lanes=w,pe_um2=pe,link_um2=relay,control_um2=control,
                       best_cache=ca,best_dual=du)
            for k,(c,a) in hw.items():
                fixed[k+'_cols']=c
                fixed[k+'_area']=a
            for k in ('cache','dual','dual_floor','paired','skew','lose1','lose2','lose4','lose8'):
                fixed[k+'_ms']=total(w,k)*5e-6/count
            for comp,other in [('cache',ca),('dual',du)]:
                target=total(other,comp)
                margin=target-total(w,'skew')
                fixed[comp+'_gain_pct']=100*margin/target
                fixed[comp+'_overhead_pct']=100*margin/total(w,'skew')
                fixed[comp+'_break_even_ns']=5*target/total(w,'skew')
                fixed[comp+'_wins']=sum(r[tag] for r,s in zip(choices[w],choices[other])
                                          if r['skew']<s[comp])
                for k in ('blocks','steps','pairs'):
                    fixed[comp+'_extra_per_'+k]=margin/total(w,k)
            result.append(fixed)
    return result


def sensitivity(inputs):
    unit=read(ROOT/'results/asic/unit/area.csv')
    params={}
    for r in unit:
        w=int(r['width'])
        path='overlay8.csv' if w==8 else 'overlay.csv'
        controls={z['case']:float(z['overlay_um2']) for z in read(ROOT/'results/asic'/path)
                  if int(z['heads'])==32 and int(z['lanes'])==w}
        delta=(controls['ram']-controls['broadcast'])/3
        params[w]=(float(r['area_um2']),round(delta,3))
    assert set(params)=={4,8}
    results=[]
    for control in (0,2900000,5800000,11600000,29000000):
        data=[r for w,p in params.items() for r in run(inputs,w,*p,control)]
        group=summary(data,params,control)
        results.extend(group)
        if control==5800000:
            write(OUT/'mapped_lengths.csv',data)
            write(OUT/'mapped_area.csv',group)
        print('common reserve in square microns',control,
              [round(r['dual_gain_pct'],4) for r in group if r['lanes']==8],flush=True)
    write(OUT/'sensitivity.csv',results)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--pe4',type=float,default=54351.324)
    cli.add_argument('--pe8',type=float,default=90909.68)
    cli.add_argument('--relay4',type=float,default=6325.)
    cli.add_argument('--relay8',type=float,default=None)
    cli.add_argument('--control',type=float,default=0)
    cli.add_argument('--label',default='proxy')
    cli.add_argument('--sensitivity',action='store_true')
    args=cli.parse_args()
    assert args.label.isidentifier()
    r8=read(ROOT/'results/linked/kv8_estimate.csv')[0]
    params={4:(args.pe4,args.relay4),8:(args.pe8,args.relay8 or float(r8['area_um2']))}
    inputs=read(TRACE/'lengths.csv')
    if args.sensitivity:
        OUT.mkdir(exist_ok=True,parents=True)
        sensitivity(inputs)
        raise SystemExit
    rows=[r for w,p in params.items() for r in run(inputs,w,*p,args.control)]
    results=summary(rows,params,args.control)
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/(args.label+'_lengths.csv'),rows)
    write(OUT/(args.label+'_area.csv'),results)
    for r in results:
        print(r['trace'],r['lanes'],r['cache_cols'],r['dual_cols'],r['pair_cols'],
              *[round(r[k],5) for k in ('cache_ms','dual_ms','paired_ms','skew_ms',
                                       'cache_gain_pct','dual_gain_pct','dual_extra_per_steps')])
