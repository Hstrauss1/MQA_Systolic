"""Original stationary-KV scan. Count Q/state reinjection and price ghost slots.

Fixed C physical columns drain after every tile. The final KV prefix may
be shorter by masking its unused columns. Each new pass re-enters PE0.
Report lower bounds, never throughput estimates from a different dataflow.
"""
import argparse
from functools import lru_cache
from typing import NamedTuple
from unittest.mock import patch

import adaptive_prefill
from experiment_linked import Linked

from experiment_width import ROOT, read, write
from real_trace import histogram


OUT = ROOT/'results/stationary'
GEOMETRY = {4:(329,115),8:(196,71)}
CAPS = (0,2,8,32,64,128,256)
RATES = (128,512)
POLICIES = ('scan','front','tail','two_windows','tail_q')
TRACES = ('code','conv','pooled')
MIB = 1<<20


def ceil(a,b):
    return (a+b-1)//b


class Array(NamedTuple):
    cols: int
    lanes: int
    interval: int
    heads: int = 32
    dim: int = 128
    carry_port: int = 256
    edge_port: int = 512
    launch: int = 14

    @property
    def query(self):
        return self.heads*self.dim*2

    @property
    def state(self):
        return self.heads*(self.dim+2)*4

    @property
    def kv(self):
        return self.dim*4


def partitions(n,c,slots,policy):
    """Return query intervals in increasing order. First C need no carry."""
    if policy not in POLICIES or min(n,c)<1 or slots<0:
        raise ValueError('Invalid schedule')
    if policy=='scan' or n<=c:
        yield 0,n
        return
    if not slots:
        raise ValueError('One resident tuple required for a bounded group')
    size = slots*(2 if policy=='two_windows' else 1)
    count = ceil(n-c,size)
    first = c+size if policy=='front' else n-(count-1)*size
    lo = 0
    for i in range(count):
        hi = min(n,first+i*size)
        yield lo,hi
        lo = hi


def packets(n,c):
    """Prefix sum of 1 + floor(query_index/C) for the first n queries."""
    full,tail = divmod(n,c)
    return c*full*(full+1)//2 + tail*(full+1)


@lru_cache(50000)
def scan_group(hw,lo,hi,loaded,keep,cache_q):
    """All tiles of one query group. Accumulate per-tile device lower bounds.

    DRAM KV transfer, local KV installation and launch precede the scan.
    Within a tile overlap compute, single-port SRAM and bidirectional DRAM
    optimistically. No unfinished work can overlap the next tile.
    """
    c,s,q,k = hw.cols,hw.state,hw.query,hw.kv
    total128 = total512 = 0
    for start in range(0,hi,c):
        width = min(c,loaded-start)
        current = hi-max(lo,start)
        left = max(0,hi-max(lo,start+c))
        old = current if start else 0
        incoming,outgoing = min(old,keep),min(left,keep)
        spill = old+left-incoming-outgoing
        ext = (0 if cache_q and start else current*q)+(current-left)*q+spill*s
        local = (incoming+outgoing)*s
        if cache_q:
            local += q*(incoming if start else outgoing)
        core = (current+c-1)*hw.interval
        pe0 = current*q+old*s
        bound = max(core,ceil(local,hw.carry_port),ceil(pe0,hw.edge_port),
                    ceil(current*s,hw.edge_port))
        install = width*(hw.dim//hw.lanes)+hw.launch
        total128 += install+ceil(width*k,128)+max(bound,ceil(ext,128))
        total512 += install+ceil(width*k,512)+max(bound,ceil(ext,512))
    return total128,total512


def account(n,hw,capacity,policy):
    c,s,q = hw.cols,hw.state,hw.query
    cache = policy=='tail_q'
    keep = capacity//(s+cache*q)
    scans = list(partitions(n,c,keep,policy))
    groups = len(scans)
    sent = packets(n,c)
    reinject = sent-n
    loads = tile_count = excess = peak = 0
    lower128 = lower512 = 0
    for lo,hi in scans:
        # The original rectangles() loads up to the ungrouped KV endpoint.
        tiles = ceil(hi,c)
        loaded = min(n,tiles*c) if policy=='front' else hi
        loads += loaded
        tile_count += tiles
        peak = max(peak,min(keep,max(0,hi-max(lo,c))))
        # The longest-lived suffix stays resident at each boundary.
        spilled_end = max(lo,hi-keep)
        excess += packets(spilled_end,c)-packets(lo,c)-(spilled_end-lo)
        a,b = scan_group(hw,lo,hi,loaded,keep,cache)
        lower128 += a
        lower512 += b
    assert 0<=excess<=reinject and (not cache or excess==0)
    assert groups==1 or policy in ('two_windows','front','tail','tail_q')
    slots = sent+(c-1)*tile_count
    active = n*(n+1)//2
    kv = loads*hw.kv
    qr = q*(n if cache else sent)
    spill = excess*2*s
    local = (reinject-excess)*2*s
    if cache:
        local += q*(max(0,n-c)+reinject)
    return dict(queries=n,passes=ceil(n,c),groups=groups,tiles=tile_count,packets=sent,
                reinjections=reinject,active=active,masked=c*sent-active,
                bubbles=c*(c-1)*tile_count,slots=slots,
                occupancy_pct=100*active/(c*slots),pe0_bytes=sent*q+reinject*s,
                ungrouped_state_bytes=max(0,n-c)*s,
                ungrouped_q_state_bytes=max(0,n-c)*(s+q),
                peak_bytes=peak*(s+cache*q),spill_records=excess,spill_bytes=spill,
                carry_bytes=local,kv_tokens=loads,kv_bytes=kv,q_bytes=qr,
                dram_bytes=kv+qr+spill+n*q,install_cycles=loads*(hw.dim//hw.lanes),
                core_cycles=slots*hw.interval,floor128=lower128,floor512=lower512)


def quantile(rows,tag,pct):
    rank = ceil(sum(r[tag] for r in rows)*pct,100)
    acc = 0
    for r in rows:
        acc += r[tag]
        if acc>=rank:
            return r['tokens']


def aggregate(rows,hw,mib,policy):
    # A single fixed policy at every length. No per-request oracle.
    records = [account(r['tokens'],hw,mib*MIB,policy) for r in rows]
    result = []
    for tag in TRACES:
        counts = [r[tag] for r in rows]
        total = sum(counts)
        values = {}
        for field in ('queries','packets','reinjections','groups','tiles','kv_tokens',
                      'spill_bytes','carry_bytes','kv_bytes','dram_bytes','pe0_bytes',
                      'active','masked','bubbles','slots','core_cycles','install_cycles',
                      'floor128','floor512'):
            values[field] = sum(k*r[field] for k,r in zip(counts,records))
        result.append(dict(trace=tag,requests=total,lanes=hw.lanes,cols=hw.cols,
                   heads=hw.heads,dim=hw.dim,capacity_mib=mib,policy=policy,
                   state_slots=mib*MIB//hw.state,packet_slots=mib*MIB//(hw.state+hw.query),
                   grouped_requests=sum(k for k,r in zip(counts,records) if r['groups']>1),
                   spill_requests=sum(k for k,r in zip(counts,records) if r['spill_bytes']),
                   usage_pct=100*values['active']/(hw.cols*values['slots']),
                   packet_mean=values['packets']/total,tiles_mean=values['tiles']/total,
                   kv_MB=values['kv_bytes']/1e6/total,dram_MB=values['dram_bytes']/1e6/total,
                   spill_MB=values['spill_bytes']/1e6/total,carry_MB=values['carry_bytes']/1e6/total,
                   pe0_MB=values['pe0_bytes']/1e6/total,
                   floor128_ms=values['floor128']*5e-6/total,
                   floor512_ms=values['floor512']*5e-6/total,**values))
    return result


def events(n,hw,mib,bw,policy):
    """Reuse the finite-FIFO linked simulator with only its tile list changed.

    This scoped override is local to this single-threaded command. The
    simulator, arbiter and bank models remain unmodified on disk.
    """
    code = 2 if policy=='tail_q' else 0 if policy in ('scan','two_windows') else 1
    m = Linked(tokens=n,cols=hw.cols,heads=hw.heads,macs=hw.lanes,bandwidth=bw,
               carry_mib=mib,banks=hw.carry_port//16,upper=hw.interval)
    assert hw.dim==128 and hw.carry_port==m.port and m.ii==hw.interval
    def layout(m,code):
        keep = m.slots(code)
        c = m.cols
        for lo,hi in partitions(m.tokens,c,keep,policy):
            loaded = min(m.tokens,ceil(hi,c)*c) if policy=='front' else hi
            local = max(lo,min(c,loaded),hi-keep)
            for start in range(0,hi,c):
                yield adaptive_prefill.Tile(max(lo,start),hi,start,min(loaded,start+c),local)
    if policy in ('scan','front'):
        assert list(layout(m,code))==list(adaptive_prefill.plan(m,code))
    with patch.object(adaptive_prefill,'plan',layout):
        sim = adaptive_prefill.simulate(m,code,split_q=code==2)
    counts = account(n,hw,mib*MIB,policy)
    for target,source in (('dram_bytes','dram_bytes'),('sram_bytes','carry_bytes'),
                          ('packets','packets'),('spill_bytes','spill_bytes'),
                          ('tiles','tiles'),('peak_bytes','peak_bytes')):
        assert sim[target]==counts[source],(target,sim[target],counts[source],policy,n)
    cycles = sim['cycles']+counts['install_cycles']
    assert cycles>=counts[f'floor{bw}']
    return cycles


def event_sample(rows,strata=24,ports=False):
    # Each midpoint represents the exact number of requests in its stratum.
    weights = {}
    for tag in TRACES[:2]:
        requests = [r['tokens'] for r in rows for _ in range(r[tag])]
        for j in range(strata):
            a,b = j*len(requests)//strata,(j+1)*len(requests)//strata
            n = requests[(a+b)//2]
            row = weights.setdefault(n,dict(code=0,conv=0,pooled=0))
            row[tag] += b-a
            row['pooled'] += b-a
    records = []
    if ports:
        for w,(c,ii) in GEOMETRY.items():
            for mib in (8,32,64):
                for port in (256,512):
                    hw = Array(c,w,ii,carry_port=port)
                    part = []
                    for n,weight in sorted(weights.items()):
                        r = dict(**weight)
                        for p in ('scan','tail','tail_q'):
                            r[p] = events(n,hw,mib,512,p)
                        part.append(r)
                    for tag in TRACES:
                        count = sum(r[tag] for r in part)
                        def ms(key):
                            return sum(r[tag]*r[key] for r in part)*5e-6/count
                        records.append(dict(trace=tag,lanes=w,cols=c,capacity_mib=mib,
                          carry_B_per_clock=port,dram_B_per_clock=512,weight=count,
                          lengths=len(part),scan_ms=ms('scan'),tail_ms=ms('tail'),
                          tail_q_ms=ms('tail_q')))
                    print(records[-1],flush=True)
        write(OUT/'capacity_ports.csv',records)
        return
    old = {(int(r['lanes']),int(r['tokens'])):int(r['cycles'])
           for r in read(ROOT/'results/gap/banked_bank_1.csv')}
    for w,(c,ii) in GEOMETRY.items():
        hw = Array(c,w,ii)
        for n,weight in sorted(weights.items()):
            r = dict(lanes=w,cols=c,tokens=n,**weight)
            for bw in RATES:
                for p in POLICIES:
                    result = events(n,hw,8,bw,p)
                    if p=='scan' and bw==512:
                        assert result==old[w,n]
                    r[f'{p}_{bw}'] = result
            records.append(r)
        print('event sample',w,len(weights),'lengths',flush=True)
    write(OUT/'capacity_events.csv',records)
    summary = []
    for w in GEOMETRY:
        part = [r for r in records if r['lanes']==w]
        for tag in TRACES:
            count = sum(r[tag] for r in part)
            for bw in RATES:
                clocks = {p:sum(r[tag]*r[f'{p}_{bw}'] for r in part) for p in POLICIES}
                summary.append(dict(trace=tag,lanes=w,capacity_mib=8,bandwidth=bw,
                                    weight=count,lengths=len(part),
                                    **{p+'_ms':v*5e-6/count for p,v in clocks.items()}))
    write(OUT/'capacity_event_means.csv',summary)
    for r in summary:
        if r['trace']=='pooled':
            print(r,flush=True)


def main(sample=False,ports=False):
    rows = histogram()
    for r in rows:
        r['pooled'] = r['code']+r['conv']
    assert len(rows)==4119 and sum(r['pooled'] for r in rows)==28185
    OUT.mkdir(parents=True,exist_ok=True)
    if sample or ports:
        event_sample(rows,ports=ports)
        return
    summary,thresholds,cases = [],[],[]
    for w,(c,ii) in GEOMETRY.items():
        hw = Array(c,w,ii)
        for tag in TRACES:
            for pct in (50,90,95,99,100):
                n = quantile(rows,tag,pct)
                survivors = max(0,n-c)
                thresholds.append(dict(trace=tag,lanes=w,cols=c,percentile=pct,tokens=n,
                        survivors=survivors,state_MiB=survivors*hw.state/MIB,
                        state_q_MiB=survivors*(hw.state+hw.query)/MIB))
        for mib in CAPS:
            for policy in POLICIES if mib else ('scan',):
                group = aggregate(rows,hw,mib,policy)
                summary.extend(group)
                if mib==8:
                    for n in (c,c+1,1024,2048,4096,8192,14050):
                        cases.append(dict(lanes=w,cols=c,capacity_mib=mib,policy=policy,
                                          **account(n,hw,mib*MIB,policy)))
                    r = group[-1]
                    print(w,policy,r['spill_requests'],*[round(r[f],4) for f in
                          ('usage_pct','kv_MB','spill_MB','dram_MB','floor128_ms','floor512_ms')],flush=True)
        scan_group.cache_clear()
    write(OUT/'capacity.csv',summary)
    write(OUT/'capacity_thresholds.csv',thresholds)
    write(OUT/'capacity_cases.csv',cases)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--events',action='store_true')
    cli.add_argument('--ports',action='store_true')
    args = cli.parse_args()
    main(args.events,args.ports)
