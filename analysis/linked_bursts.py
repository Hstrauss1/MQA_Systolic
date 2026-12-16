"""Paired burst sensitivity at the 580 mm² register-buffered geometry."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from adaptive_prefill import simulate, NAMES
from experiment_linked import H, Linked, OUT, geometry, profile, read, write
from width_bursts import conditions


class Loader:
    """Serialize the physical KV port after DMA, advancing the service calendar."""
    def __init__(self, channel, machine):
        self.channel=channel
        self.limit=machine.tokens*512
        self.rate=4*machine.macs
        self.total=0

    def __getattr__(self, attr):
        return getattr(self.channel,attr)

    def reserve(self, earliest, offset, size, write):
        end=self.channel.reserve(earliest,offset,size,write)
        if offset<self.limit:
            assert not write and offset+size<=self.limit and size%512==0
            self.total+=size
            return end+size//self.rate
        return end


def evaluate(args):
    condition,n,costs=args
    calendar=condition.trace()
    rows=[]
    for w in (4,8):
        cols,_=geometry(costs,w,580)
        m=Linked(tokens=n,cols=cols,heads=H,macs=w,banks=16,carry_mib=8,upper=15+384//w+w)
        row=dict(tokens=n,lanes=w,cols=cols,family=condition.family,scale=condition.scale,
                 duty=condition.low_quarters/4,trial=condition.trial,seed=condition.seed)
        for p,name in enumerate(NAMES):
            bus=Loader(condition.channel(m,calendar),m)
            result=simulate(m,p,dram=bus)
            assert result['kv_bytes']==bus.total
            assert result['dram_bytes']<=bus.data_capacity<=bus.capacity(0,result['cycles'])
            row[name]=result['cycles']
        rows.append(row)
    return rows


def main():
    costs=profile()
    selected=[c for c in conditions(16) if c.family=='constant' or
              (c.family=='markov' and c.scale==32768)]
    cases=[(c,t,costs) for c,t in product(selected,(2048,8192))]
    with ProcessPoolExecutor(2) as pool:
        rows=[r for group in pool.map(evaluate,cases) for r in group]
    assert len(rows)==212
    checks=read(OUT/'replay.csv')
    reference={(int(r['tokens']),int(r['lanes']),int(r['bw']),r['policy']):int(r['cycles'])
               for r in checks if r['cap_mm2']=='580' and r['interval']!='117'}
    for r in rows:
        if r['family']=='constant' and r['scale'] in (128,512):
            for p in NAMES:
                assert r[p]==reference[r['tokens'],r['lanes'],r['scale'],p]
    write(OUT/'bursts.csv',rows)
    summaries=[]
    for t,quarters in product((2048,8192),(1,2,3)):
        mean=512-96*quarters
        summary=dict(tokens=t,slow_share=quarters/4,mean=mean)
        for key in ('constant','all','held_out'):
            times=[]
            for w in (4,8):
                part=[r for r in rows if r['tokens']==t and r['lanes']==w and
                      (r['scale']==mean if key=='constant' else r['duty']==quarters/4)]
                assert len(part)==(1 if key=='constant' else 16)
                train=part[:8] if key=='held_out' else part
                test=part[8:] if key=='held_out' else part
                best=min(NAMES,key=lambda p:sum(r[p] for r in train))
                summary[f'{key}_{w}']=best
                times.append(sum(r[best] for r in test))
            summary[f'{key}_c4_speedup']=times[1]/times[0]
        summaries.append(summary)
        print(t,quarters,[round(v,4) for k,v in summary.items() if k.endswith('speedup')])
    write(OUT/'burst_summary.csv',summaries)


if __name__=='__main__':
    main()
