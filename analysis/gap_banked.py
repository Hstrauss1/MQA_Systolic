"""Isolate per-column stationary KV savings under a fixed shared area ceiling."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from experiment_width import ROOT, read, write
from experiment_linked import profile, replay_linked
from real_trace import histogram

OUT=ROOT/'results/gap'
ASIC=ROOT/'results/asic'
CAP=580_000_000_000
HEADS=32
INTERVAL={4:115,8:71}


def costs():
    cfg=profile()
    original,banked=[json.loads((ASIC/f'{key}_map.json').read_text()) for key in ('linked','banked')]
    for r in (original,banked):
        assert '-set W 4 -set H 1 -set C 2' in r['script']
    assert banked['macros']==original['macros']+4
    delta=round((original['area_um2']-banked['area_um2'])*1000/2)
    for w in INTERVAL:
        cfg[f'link{w}']=round(float(read(ROOT/f'results/sram/s{w}_estimate.csv')[0]['area_um2'])*1000)
        cfg[f'cache{w}']=round(float(read(ASIC/f'unit/u{w}_estimate.csv')[0]['area_um2'])*1000)
        cfg[f'bank{w}']=(cfg['kv4']-delta)*(w//4)
    return cfg


def geometry(cfg,w,h,control_pct,kind):
    reserve=CAP*control_pct//100
    kv=cfg[f'bank{w}']
    if kind in ('cached','dual'):
        streams=1 if kind=='cached' else 2
        fixed=2*streams*kv
        inc=h*cfg[f'cache{w}']
        quantum=streams
    else:
        kv={'dff':cfg[f'kv{w}'],'bank':kv,'free':0}[kind]
        inc=h*cfg[f'link{w}']+kv
        fixed=h*(cfg[f'edge{w}']-cfg[f'link{w}'])
        quantum=1
    c=(CAP-reserve-fixed)//inc//quantum*quantum
    area=reserve+fixed+c*inc
    assert 1<c and area<=CAP<area+inc*quantum
    return dict(lanes=w,heads=h,reserve_pct=control_pct,kind=kind,cols=c,
                area_mm2=area/1e9,spare_mm2=(CAP-area)/1e9,
                per_column_um2=inc/1000,shared_kv_um2=kv/1000,
                fixed_adjustment_um2=fixed/1000)


def sweep(jobs,pct,kind):
    cfg=costs()
    OUT.mkdir(exist_ok=True,parents=True)
    lengths=histogram()
    tasks=[]
    for w in INTERVAL:
        g=geometry(cfg,w,HEADS,pct,kind)
        print(g,flush=True)
        for row in lengths:
            tasks.append((580,w,g['cols'],g['area_mm2'],row['tokens'],512,0,INTERVAL[w]))
    tasks.sort(key=lambda x:-x[4])
    data=[]
    with ProcessPoolExecutor(jobs) as pool:
        for i,r in enumerate(pool.map(replay_linked,tasks,chunksize=4),1):
            data.append(r)
            if i%1000==0 or i==len(tasks):
                print(kind,pct,i,len(tasks),r['tokens'],flush=True)
    write(OUT/f'banked_{kind}_{pct}.csv',data)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,default=2,choices=(1,2))
    cli.add_argument('--reserve',type=int,default=1,choices=(0,1))
    cli.add_argument('--kind',default='bank',choices=('bank','dff'))
    args=cli.parse_args()
    sweep(args.jobs,args.reserve,args.kind)
