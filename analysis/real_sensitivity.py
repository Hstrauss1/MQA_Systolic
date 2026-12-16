"""Compare all three linked policies on exact empirical prompt quantiles."""
import argparse
from functools import lru_cache

from experiment_linked import geometry, profile, replay_linked
from real_attention import DESIGNS, DIGEST, DEST, MODELS, floors, percentile, read, schedule, write

def hardware(sram):
    costs = profile()
    if sram:
        root = DEST.parent/'sram'
        for w in DESIGNS:
            r = read(root/f's{w}_estimate.csv')[0]
            assert int(r['width'])==w and float(r['period_ns'])<=5
            costs[f'link{w}'] = round(float(r['area_um2'])*1000)
    return {w:geometry(costs,w,580) for w in DESIGNS}


@lru_cache(None)
def point(n,w,bw,cols,area):
    ii = DESIGNS[w][1]
    row = dict(cols=cols,area_mm2=area,interval=ii)
    choices = [replay_linked((580,w,cols,area,n,bw,p,ii)) for p in range(3)]
    best = min(choices,key=lambda r:r['cycles'])
    for r in choices:
        row[r['policy']] = r['cycles']
    row.update(winner=best['policy'],linked=best['cycles'],linked_bytes=best['dram_bytes'])
    for mode in MODELS[:4]:
        result = schedule(n,w,bw,mode,geometry=(cols,ii))
        row[mode] = result['cycles']
        row[mode+'_bytes'] = result['bytes']
    for mode,r in floors(n,w,bw,geometry=(cols,ii)).items():
        row[mode] = r['cycles']
    return row


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--sram',action='store_true')
    args = cli.parse_args()
    hw = hardware(args.sram)
    print(hw,flush=True)
    sizes = read(DEST/'lengths.csv')
    base = {(int(r['tokens']),int(r['lanes'])):int(r['cycles'])
            for r in read(DEST/'linked_512_0.csv')}
    rows = []
    for tag in DIGEST:
        hist = [(int(r['tokens']),int(r[tag])) for r in sizes if int(r[tag])]
        for p in (5,10,25,50,75,90,95,99,100):
            n = percentile(hist,p/100)
            for w in DESIGNS:
                for bw in (128,512):
                    result = point(n,w,bw,*hw[w])
                    if bw==512 and not args.sram:
                        assert result['spill']==base[n,w]
                    rows.append(dict(trace=tag,percentile=p,tokens=n,lanes=w,bw=bw,**result))
            print(tag,p,n,flush=True)
    write(DEST/('quantiles_sram.csv' if args.sram else 'quantiles.csv'),rows)
