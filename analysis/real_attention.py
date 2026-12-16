"""Matched arithmetic and memory budgets on exact Azure context lengths.

Only linked uses the existing RTL-calibrated event model. The other schedules
are counterfactual mappings. See experimental/real-workloads.md for limits.
"""
from collections import defaultdict
import argparse
from math import ceil

from adaptive_prefill import divup
from carry_dram import CarryDram
from experiment_width import H, NS, read, write
from real_trace import DESIGNS, DEST, DIGEST

D = 128
Q = H*D*2
KV = D*4
STATE = H*(D+2)*4
ROW = 65536
SRAM = 8*2**20
LOCAL = 16*16
PORT = 512
LAUNCH = 14
KEY_TILE = 128
MODELS = ('dense','triangular','tiled','cached','linked','packed_floor','tiled_floor')


def blocks(n,c):
    """Smallest block first to minimize the sum of causal prefix lengths."""
    first = n%c or c
    for hi in range(first,n+1,c):
        yield max(0,hi-c),hi


class Schedule:
    """Blocking DMA via shared scratch. No overlap across separate requests."""
    def __init__(self,bw):
        self.bus = CarryDram(bw,row_bytes=ROW)
        self.now = 0
        self.peak = self.sram = self.compute = 0

    def transfer(self,addr,size,write=False):
        # Stream one contiguous DMA between DRAM and a striped SRAM buffer.
        # A 256 B/cycle SRAM sink/source can throttle a faster DRAM burst.
        # Conservatively price the slower beat rate, without hiding row costs.
        assert addr%64==size%64==0 and size<=SRAM
        self.peak = max(self.peak,size)
        self.sram += size
        before = self.bus.data_cycles
        self.now = self.bus.reserve(self.now,addr,size,write)
        duration = self.bus.data_cycles-before
        self.now += max(0,divup(size,LOCAL)-duration)

    def execute(self,cycles,nbytes):
        # Interleave local SRAM beats with PE work, including all read and
        # write traffic on the same single-port striped store.
        self.now += max(cycles,divup(nbytes,LOCAL))
        self.sram += nbytes
        self.compute += cycles

    def result(self):
        traffic = self.bus.read_bytes+self.bus.write_bytes
        assert self.now>=self.bus.busy_cycles and self.now>=self.compute
        assert self.now*LOCAL >= self.sram and self.now*self.bus.bandwidth>=traffic
        return dict(cycles=self.now,bytes=traffic,local_bytes=self.sram,peak=self.peak,
                    compute=self.compute)


def layout(n):
    # Logical, row-aligned regions. The caller supplies the indicated packing.
    q = 0
    out = divup(n*Q,ROW)*ROW
    k = 2*out
    v = k+divup(n*KV//2,ROW)*ROW
    score = v+divup(n*KV//2,ROW)*ROW
    weight = score+divup(n*n*H*4,ROW)*ROW
    return q,out,k,v,score,weight


def schedule(n,w,bw,model,*,geometry=None):
    """One causal MQA prefill. Costs exclude the common final divide."""
    cols,ii = geometry or DESIGNS[w]
    assert model in ('dense','triangular','tiled','cached')
    q,o,k,v,s,p = layout(n)
    c = cols-1   # edge position lacks its own query and accumulator registers
    assert c*Q<=SRAM and c*KEY_TILE*H*4+KEY_TILE*KV<=SRAM
    s0 = s
    job = Schedule(bw)
    keys = 0
    cached = n*KV if model=='cached' else 0
    batch = min(c,(SRAM-cached)//Q)
    assert batch>0
    if cached:
        job.transfer(k,cached)
        job.peak = cached+min(batch,n)*Q
    for lo,hi in blocks(n,c):
        b = hi-lo
        stop = n if model=='dense' else hi
        keys += stop
        job.now += LAUNCH
        for start in range(lo,hi,batch):
            size = min(batch,hi-start)*Q
            job.transfer(q+start*Q,size)
            job.execute(divup(size,min(PORT,H*w*2)),size)
        if model=='cached':
            # Use two of the C existing K/V stores as alternating sources.
            # A new broadcast network fans out each key across all positions.
            # One load primes the pipe. Later loads fit inside the PE interval.
            assert D//w<=ii and KV<=LOCAL*(D//w)
            job.execute(D//w+stop*ii,stop*KV)
        elif model=='tiled':
            # Hold Q, running max, denominator and output locally. The entire
            # KV prefix fits the available scratch for this particular trace.
            job.transfer(k,stop*KV)
            # Disallow overlap of the one-key load with an active update.
            job.execute(stop*(ii+D//w),stop*KV)
        else:
            # Three unfused stages. One scalar score or exponential per live
            # head and key. Save each row maximum while forming its scores.
            # Layout is query block, key, query within block, head.
            for j in range(0,stop,KEY_TILE):
                a = min(KEY_TILE,stop-j)
                size = a*b*H*4
                job.peak = max(job.peak, size+a*KV//2)
                job.transfer(k+j*KV//2,a*KV//2)
                job.execute(a*(D//w+w-1+3),a*KV//2+size)
                job.transfer(s+j*b*H*4,size,True)
            for j in range(0,stop,KEY_TILE):
                a = min(KEY_TILE,stop-j)
                size = a*b*H*4
                job.transfer(s+j*b*H*4,size)
                # In-place exp(score - max), plus the denominator reduction.
                job.execute(a+6,2*size)
                job.transfer(p+j*b*H*4,size,True)
            for j in range(0,stop,KEY_TILE):
                a = min(KEY_TILE,stop-j)
                size = a*b*H*4
                job.transfer(p+j*b*H*4,size)
                job.transfer(v+j*KV//2,a*KV//2)
                job.execute(a*(D//w+1),size+a*KV//2)
            s += b*stop*H*4
            p += b*stop*H*4
        # Extract the complete FP32 state. As in linked, the external
        # result is FP16 and normalization latency is outside the model.
        for start in range(lo,hi,batch):
            count = min(batch,hi-start)
            job.execute(count*divup(STATE,PORT),count*Q)
            job.transfer(o+start*Q,count*Q,True)
    r = job.result()
    r['key_steps'] = keys
    assert r['bytes']==2*Q*n+(cached or keys*KV)+4*(s-s0)
    assert r['peak']<=SRAM
    return r


def floors(n,w,bw,*,geometry=None):
    """Favorable limits with zero control cost, stalls, packing or tile waste."""
    c,ii = geometry or DESIGNS[w]
    pairs = n*(n+1)//2
    base = n*(2*Q+KV)
    packed = 4*H*pairs
    # Unfused uses fully occupied multiply lanes for QK and PV, with
    # independent phase barriers and free exp/reduction arithmetic.
    matmul = divup(pairs*D,c*w)
    phase = max(matmul,divup(n*(Q+KV//2)+packed,bw))
    return dict(
        packed_floor=dict(cycles=2*phase+divup(2*packed,bw),bytes=base+4*packed),
        tiled_floor=dict(cycles=max(divup(pairs*ii,c),divup(base,bw)),bytes=base))


def replay(bw=512,policy=0,sram=False):
    prefix='sram_' if sram else ''
    linked = {(int(r['tokens']),int(r['lanes'])):r
              for r in read(DEST/f'{prefix}linked_{bw}_{policy}.csv')}
    sizes = read(DEST/'lengths.csv')
    assert len(linked)==len(sizes)*len(DESIGNS)
    rows = []
    for size in sizes:
        n = int(size['tokens'])
        for w,(default,ii) in DESIGNS.items():
            cols = {4:327,8:197}[w] if sram else default
            r = linked[n,w]
            assert (int(r['cols']),int(r['interval']),int(r['bw']))==(cols,ii,bw)
            record = dict(**size,lanes=w,cols=cols,ii=ii,bw=bw,policy=r['policy'])
            alternatives = {name:schedule(n,w,bw,name,geometry=(cols,ii))
                            for name in ('dense','triangular','tiled','cached')}
            alternatives.update(floors(n,w,bw,geometry=(cols,ii)))
            alternatives['linked'] = dict(cycles=int(r['cycles']),bytes=int(r['dram_bytes']))
            for model in MODELS:
                for key,v in alternatives[model].items():
                    record[model+'_'+key] = v
            assert record['packed_floor_cycles']<=record['triangular_cycles']<=record['dense_cycles']
            assert record['tiled_floor_cycles']<=min(record['tiled_cycles'],record['linked_cycles'],
                                                     record['cached_cycles'])
            rows.append(record)
    write(DEST/f'{prefix}per_length_{bw}_{policy}.csv',rows)
    return rows


def percentile(pairs,q):
    """Nearest-rank quantile of a frequency histogram."""
    remaining = ceil(sum(v for k,v in pairs)*q)
    for k,v in sorted(pairs):
        remaining -= v
        if remaining<=0:
            return k
    raise ValueError('empty histogram')


def aggregate(rows,bw=512,policy=0,sram=False):
    summary = []
    for tag in DIGEST:
        for w in DESIGNS:
            parts = defaultdict(list)
            for r in rows:
                if int(r['lanes'])!=w or not int(r[tag]):
                    continue
                t = int(r['tokens'])
                parts['all'].append(r)
                parts['1-512' if t<=512 else '513-2048' if t<=2048 else '2049+'].append(r)
            for bucket,part in parts.items():
                weights = [int(r[tag]) for r in part]
                count = sum(weights)
                def total(field):
                    return sum(int(r[field])*f for r,f in zip(part,weights))
                for m in MODELS:
                    values = [(int(r[m+'_cycles']),f) for r,f in zip(part,weights)]
                    cycles = total(m+'_cycles')
                    linked = total('linked_cycles')
                    result = dict(trace=tag,lanes=w,bw=bw,bucket=bucket,requests=count,model=m,
                                  mean_tokens=total('tokens')/count,
                                  median_tokens=percentile([(int(r['tokens']),f) for r,f in zip(part,weights)],.5),
                                  total_cycles=cycles,mean_ms=cycles*NS/count/1e6,
                                  p50_ms=percentile(values,.5)*NS/1e6,
                                  p95_ms=percentile(values,.95)*NS/1e6,
                                  p99_ms=percentile(values,.99)*NS/1e6,
                                  mean_MB=total(m+'_bytes')/count/1e6,
                                  cycles_over_linked=cycles/linked,
                                  linked_wins=sum(f for (v,f),r in zip(values,part)
                                                  if v>int(r['linked_cycles'])))
                    summary.append(result)
    prefix='sram_' if sram else ''
    write(DEST/f'{prefix}summary_{bw}_{policy}.csv',summary)
    return summary


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--sram',action='store_true')
    args = cli.parse_args()
    for r in aggregate(replay(sram=args.sram),sram=args.sram):
        if r['bucket']=='all':
            print(r['trace'],r['lanes'],r['model'],round(r['mean_ms'],4),
                  round(r['cycles_over_linked'],3),r['linked_wins'])
