"""Equal-PE-area prefill sweeps using measured RTL issue intervals.

Array timing is a projection. At fixed clock, all machines receive the same
external data rate. Reserve one initiation interval per horizontal and vertical
step. The measured interval includes the dot, so do not add a second dot fill.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

from adaptive_prefill import Machine, NAMES, plan, simulate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/width'
DESIGNS = ('w1','w2','b2','w4','b4','w8','b8','w16','b16','c1','c2','c4','c8','c16')
CAPS = (85,170,340)
LENGTHS = (512,2048,8192)
H, NS = 32, 5


class Array(Machine):
    def depth(self, width):
        return (width+self.heads-1)*self.ii


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def mappings(folder):
    estimates = {k:read(folder/f'{k}_estimate.csv')[0] for k in DESIGNS}
    numerics = read(OUT/'numerics.csv')
    feed = {(r['design'],int(r['port'])):int(r['ii']) for r in read(OUT/'feed.csv')}
    for k,r in estimates.items():
        assert r['design']==k and float(r['period_ns']) <= NS
        assert int(r['over_cap'])==0 and int(r['path_clips'])==0
        times = {int(float(v['mean_cycles']))+1 for v in numerics
                 if v['mode']==k and v['stalls']=='0'}
        assert times == {feed[k,16]}
        r['interval'] = feed[k,16]
        r['isolated_ns'] = float(r['period_ns'])*r['interval']
        r['isolated_area_efficiency'] = (estimates['w1']['isolated_ns']*float(estimates['w1']['area_um2'])
                                         / (r['isolated_ns']*float(r['area_um2'])))
    write(folder/'mapped.csv',list(estimates.values()))
    return estimates,feed


@lru_cache(None)
def replay(t,cols,dot,ii,bw,policy):
    m = Array(tokens=t,cols=cols,heads=H,macs=dot,bandwidth=bw,
              carry_mib=8,banks=16,upper=ii)
    assert m.ii==ii
    r = simulate(m,policy)
    # Count full causal diagonal rectangles, consistent with the timing model.
    updates = H*sum((x.hi-x.lo)*(x.stop-x.start) for x in plan(m,policy))
    assert H*t*(t+1)//2 <= updates <= H*t*t
    assert updates*ii <= r['cycles']*cols*H
    return dict(policy=NAMES[policy],cycles=r['cycles'],tiles=r['tiles'],
                dram_bytes=r['dram_bytes'],spill_bytes=r['spill_bytes'],
                updates=updates,utilization=updates*ii/(r['cycles']*cols*H))


def design_replays(args):
    budget,t,k,area,feed = args
    rows, alternatives = [], []
    cap = budget*10**9
    cols = cap//(area*H)
    assert cols*area*H <= cap < (cols+1)*area*H
    dot = 1 if k.startswith('w') else int(k[1:])
    geom = dict(cap_mm2=budget,tokens=t,design=k,cols=cols,used_mm2=area*cols*H/1e9)
    for port in (1,2,4,8,16):
        ii = feed[k,port]
        result = replay(t,cols,dot,ii,512,0)
        rows.append(dict(**geom,port=port,interval=ii,**result,
                         time_ms=result['cycles']*NS/1e6))
    if budget==max(CAPS):
        for bw,policy in product((32,128,512),range(3)):
            result = replay(t,cols,dot,feed[k,16],bw,policy)
            alternatives.append(dict(**geom,bw=bw,**result))
    return rows, alternatives


def sweep(folder, estimates, feed, jobs):
    # Same external interface and memory. Leave incomplete columns unused.
    rows, alternatives = [], []
    cases = [(budget,t,k,round(float(estimates[k]['area_um2'])*1000),feed)
             for budget,t,k in product(CAPS,LENGTHS,DESIGNS)]
    with ProcessPoolExecutor(jobs) as pool:
        for part,extra in pool.map(design_replays,cases):
            rows.extend(part)
            alternatives.extend(extra)
    index = {(r['cap_mm2'],r['tokens'],r['port'],r['design']):r for r in rows}
    for key,r in index.items():
        for k in ('w1','c1'):
            r['vs_'+k] = index[key[:3]+(k,)]['cycles']/r['cycles']
    write(folder/'equal_area.csv', rows)
    write(folder/'schedules.csv', alternatives)
    for budget,t in product(CAPS,LENGTHS):
        winners = []
        for port in (1,2,4,8,16):
            r = min((index[budget,t,port,k] for k in DESIGNS),key=lambda r:r['cycles'])
            winners.append(f"{r['design']} {r['vs_c1']:.2f}x")
        print(budget,t,winners,flush=True)


def logic_energy(r, p):
    """Estimate internal pin charging and leakage at the shared clock."""
    ii = int(r['interval'])
    assert int(p['cycles_per_key']) == ii
    n = H*int(r['cols'])
    steps = int(r['cycles'])
    active = int(r['updates'])
    leakage = n*float(p['leakage_uw'])*steps*NS/1000
    clock = float(p['clock_pin_pj'])/ii
    switch = active*float(p['net_pj'])
    gated = leakage + switch + clock*active*ii
    ungated = leakage + switch + clock*steps*n
    assert ungated >= gated and gated > 0
    return dict(leakage_mj=leakage/1e9, switching_mj=switch/1e9,
                gated_mj=gated/1e9, ungated_mj=ungated/1e9,
                gated_w=gated/(steps*NS*1000), ungated_w=ungated/(steps*NS*1000))


def energy():
    # Six active keys per design. Avoid adding PE boundary pin energy to
    # internal switching. No charge for unmodeled memory or routing.
    power = {r['design']:r for r in read(ROOT/'results/power/estimates.csv')}
    rows = []
    for r in read(OUT/'equal_area.csv'):
        if int(r['port'])!=16:
            continue
        k = r['design']
        rows.append(dict(cap_mm2=r['cap_mm2'],tokens=r['tokens'],design=k,
                         cycles=int(r['cycles']),utilization=r['utilization'],
                         **logic_energy(r, power[k])))
    write(OUT/'array_energy.csv',rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--modular',action='store_true')
    cli.add_argument('--energy',action='store_true')
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    if args.energy:
        energy()
    else:
        path=OUT/'modular' if args.modular else OUT
        sweep(path,*mappings(path),args.jobs)
