"""Replay causal prompts using the actual fixed-depth lockstep row geometry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from adaptive_prefill import Machine, NAMES, plan, simulate
from experiment_width import H, NS, ROOT, read, write

OUT = ROOT/'results/linked'
WIDTHS = (4,8)
LENGTHS = (512,1024,2048,4096,8192)
CAPS = (340,580,1058)


class Linked(Machine):
    def depth(self,width):
        # All heads advance together. Masked tail traverses every column.
        return self.cols*self.ii


def profile():
    costs = {}
    for w in WIDTHS:
        for prefix in ('link','kv','edge'):
            k=f'{prefix}{w}'
            r=read(OUT/f'{k}_estimate.csv')[0]
            assert r['design']==k and float(r['period_ns'])<=NS
            assert not any(int(r[name]) for name in ('over_cap','path_clips','lookup_clips'))
            costs[k]=round(float(r['area_um2'])*1000)
    return costs


def geometry(costs,w,cap):
    first = costs[f'edge{w}']*H+costs[f'kv{w}']
    more = costs[f'link{w}']*H+costs[f'kv{w}']
    cols = 1+(cap*10**9-first)//more
    used = first+(cols-1)*more
    assert cols>1 and used<=cap*10**9<used+more
    return cols, used/1e9


def validate_rtl():
    rows = read(OUT/'numerics.csv')
    for r in rows:
        n,c,h,w=(int(r[k]) for k in ('tokens','cols','heads','lanes'))
        m=Linked(tokens=n,cols=c,heads=h,macs=w,banks=16,carry_mib=8,upper=int(r['interval']))
        tiles=list(plan(m,0))
        clocks=sum(m.depth(tile.stop-tile.start)+(tile.hi-tile.lo-1)*m.ii for tile in tiles)
        assert len(tiles)==int(r['passes'])
        assert sum(tile.hi-tile.lo for tile in tiles)*h==int(r['head_states'])
        assert int(r['load_cycles'])==n*(128//w)
        assert (clocks==int(r['compute_cycles']))==(r['stalls']=='0')
        assert m.ii==15+384//w+w
    assert len(rows)==60
    print('RTL',len(rows),'runs,',sum(int(r['head_states']) for r in rows),'head states')


def replay_linked(args):
    cap,w,cols,area,t,bw,policy,ii=args
    m=Linked(tokens=t,cols=cols,heads=H,macs=w,banks=16,carry_mib=8,
             upper=ii,bandwidth=bw)
    r=simulate(m,policy)
    # A tile boundary drains previous writes and has no subsequent reservations
    # in flight. For constant bandwidth a separate serialized KV load is additive.
    load=r['kv_bytes']//(4*w)
    cycles=r['cycles']+load
    slots=r['packets']+r['tiles']*(cols-1)
    assert slots*ii<=r['cycles'] and r['kv_bytes']==load*(4*w)
    assert r['packets']==sum(tile.hi-tile.lo for tile in plan(m,policy))
    assert r['kv_bytes']==512*sum(tile.stop-tile.start for tile in plan(m,policy))
    active=H*t*(t+1)//2
    masked=r['packets']*H*cols-active
    bubbles=H*cols*(cols-1)*r['tiles']
    assert min(masked,bubbles)>=0 and active+masked+bubbles==slots*H*cols
    return dict(cap_mm2=cap,lanes=w,cols=cols,area_mm2=area,tokens=t,bw=bw,policy=NAMES[policy],
                interval=ii,slots=slots,tiles=r['tiles'],active=active,masked=masked,bubbles=bubbles,
                useful_fraction=active*ii/(cycles*H*cols),dram_bytes=r['dram_bytes'],
                sram_bytes=r['sram_bytes'],kv_bytes=r['kv_bytes'],freeze_cycles=r['freeze_cycles'],
                kv_load_cycles=load,cycles=cycles,time_ms=cycles*NS/1e6)


def sweep(jobs):
    validate_rtl()
    areas=profile()
    intervals={(int(r['lanes']),int(r['words_per_head'])):int(r['interval'])
               for r in read(OUT/'ports.csv')}
    for w in WIDTHS:
        assert intervals[w,8]==intervals[w,16]==15+384//w+w
    cases=[(cap,w,*geometry(areas,w,cap),t,bw,p,intervals[w,8])
           for cap,w,t,bw,p in product(CAPS,WIDTHS,LENGTHS,(128,512),range(3))]
    # Give both arrays 4 FP16 words/head/clock per direction. Only c8
    # changes interval. Reuse all c4 observations instead of resimulating.
    cases.extend((cap,8,*geometry(areas,8,cap),t,bw,p,intervals[8,4])
                 for cap,t,bw,p in product(CAPS,LENGTHS,(128,512),range(3)))
    with ProcessPoolExecutor(jobs) as pool:
        rows=list(pool.map(replay_linked,cases))
    assert len(rows)==270 and intervals[4,4]==intervals[4,8]
    write(OUT/'replay.csv',rows)
    winners=[]
    for cap,t,bw,port in product(CAPS,LENGTHS,(128,512),(4,8)):
        best={}
        for w in WIDTHS:
            choices=[r for r in rows if (r['cap_mm2'],r['tokens'],r['bw'],r['lanes'])==(cap,t,bw,w)
                     and r['interval']==intervals[w,port]]
            assert len(choices)==3
            best[w]=min(choices,key=lambda r:r['cycles'])
        a,b=best[4],best[8]
        winners.append(dict(cap_mm2=cap,tokens=t,bw=bw,port_B_cycle=2*H*port,
                            cols4=a['cols'],cols8=b['cols'],
                            policy4=a['policy'],policy8=b['policy'],ms4=a['time_ms'],ms8=b['time_ms'],
                            c4_speedup=b['cycles']/a['cycles']))
    write(OUT/'winners.csv',winners)
    for cap in CAPS:
        print(cap,[(r['tokens'],r['bw'],round(r['c4_speedup'],3))
                   for r in winners if r['cap_mm2']==cap and r['port_B_cycle']==512])


def energy():
    # Extend the measured active/masked profile across all steady-state slots.
    # Idle cycles pay clock and leakage. Show zero and masked-like bubble data.
    cost={}
    for w in WIDTHS:
        k=f'link{w}'
        base={int(r['mask']):r for r in read(OUT/f'{k}_power.csv')}
        more={int(r['mask']):r for r in read(ROOT/f'results/power/internal/{k}.csv')
              if int(r['slew_ps'])==30}
        for mask in (0,1):
            r,x=base[mask],more[mask]
            assert float(r['period_ns'])==NS
            assert abs(float(r['subtotal_pj_per_key'])-float(x['base_pj']))<1e-5
            assert r['cycles_per_key']==x['cycles_per_key'] and r['seed']==x['seed']
            ck=float(x['ck_internal_pj'])+float(r['clock_pin_pj'])
            leak=float(r['leakage_pj'])
            data=float(x['subtotal_pj'])-ck-leak
            cost[w,mask]=(ck,leak,data,int(x['registers']))
    rows=[]
    gates=read(OUT/'word_gates.csv')
    ff=[float(r['ck_total_fj']) for r in read(ROOT/'results/power/internal/clock.csv')
        if r['stationary']=='1']
    assert len(ff)==2
    for r in read(OUT/'replay.csv'):
        w,cols,cycles,ii,active,masked,bubbles=(int(r[k]) for k in
            ('lanes','cols','cycles','interval','active','masked','bubbles'))
        if ii!=15+384//w+w:
            # No gate traces for rate-limited arrivals.
            continue
        ck,leak,data,flops=cost[w,0]
        mck,mleak,mdata,mflops=cost[w,1]
        assert mflops==flops and mleak==leak and min(mdata,data)>0
        # Approximate the edge PE as a buffered one. Omit the KV bank and
        # array distribution network. No charge for additional IO storage.
        total=H*cols*cycles/ii
        clock=ck*(total-masked)+mck*masked
        static=leak*total
        useful=data*active+mdata*masked
        energy0=(clock+static+useful)/1e12
        energy1=energy0+mdata*bubbles/1e12
        # Gate only the buffered positions. Account for clock cells including
        # disabled clock activity while the array waits for memory.
        pulses=int(r['slots'])
        skipped=cycles-pulses
        overhead=sum(int(g['words'])*(skipped*float(g['disabled_fj'])+
                     pulses*float(g['enabled_fj'])+cycles*float(g['leak_fj_cycle']))
                     for g in gates if int(g['lanes'])==w)
        saved=H*(cols-1)*(6144*skipped*sum(ff)/len(ff)-overhead)/1e15
        assert 0<saved<energy0<=energy1
        rows.append(dict(cap_mm2=r['cap_mm2'],lanes=w,tokens=r['tokens'],bw=r['bw'],policy=r['policy'],
                         cycles=cycles,clock_j=clock/1e12,leakage_j=static/1e12,
                         active_masked_data_j=useful/1e12,bubble_data_j=mdata*bubbles/1e12,
                         no_bubble_data_j=energy0,masked_bubble_data_j=energy1,
                         mean_w=energy1*1e9/(NS*cycles),payload_clock_opportunity_j=saved,
                         word_gated_j=energy1-saved,word_gated_w=(energy1-saved)*1e9/(NS*cycles)))
    assert len(rows)==180
    write(OUT/'array_energy.csv',rows)
    print('energy sensitivity',len(rows),'rows')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('--energy',action='store_true')
    args=cli.parse_args()
    if args.energy:
        energy()
    else:
        sweep(args.jobs)
