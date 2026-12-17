"""Finite N8 H1 C2 replay over Azure context lengths. See experimental/stripe-trace.md."""
from collections import Counter
import csv
from functools import lru_cache
import gzip
import hashlib
import io
from math import ceil
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]/'results'
OUT = ROOT/'stationary'
TRACE = ROOT/'real'
SHA = {
    'code':'54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6',
    'conv':'2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8',
}
MAIN = ('reuse',30,0)
ORDER_SHA = '777b8647f07c81df68220c7aeacb9d6aeeb8f7b37156bc385f55b83f85bcd589'
FULL = 1000/6  # MHz
BUS = (1,2,3,3.125,3.25,3.375,3.5,4,5,6,8,12,16,24,32)  # absolute bytes per 6 ns
DESIGNS = {'cached':('cached',1),'two_cached':('cached',2),'rolling2':('rolling2',1),
           'stripe4':('stripe4',1)}
TILED = ('cached','two_cached','rolling2')
if (OUT/'lean4_power.csv').is_file():
    DESIGNS['lean4'] = ('lean4',1)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (OUT/f'stripe_trace{name}.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def requests():
    """Zero-based original file order. The compressed artifact doubles as an offline input."""
    pairs = []
    # Even when only one source CSV is present, reject a bad original.
    for tag,sha in SHA.items():
        path = TRACE/f'{tag}.csv'
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError(f'Unexpected Azure digest for {tag}')
    if all((TRACE/f'{t}.csv').is_file() for t in SHA):
        for tag in SHA:
            path = TRACE/f'{tag}.csv'
            pairs.extend((tag,i,int(r['ContextTokens'])) for i,r in enumerate(read(path)))
    else:
        with gzip.open(OUT/'stripe_trace_requests.csv.gz','rt',newline='') as f:
            pairs = [(r['trace'],int(r['row']),int(r['tokens'])) for r in csv.DictReader(f)]
    counts = Counter((t,n) for t,i,n in pairs)
    expected = Counter({(t,int(r['tokens'])):int(r[t])
                        for r in read(TRACE/'lengths.csv') for t in SHA if int(r[t])})
    if counts!=expected or len(pairs)!=28185:
        raise ValueError('Unexpected prompt histogram')
    canonical = ''.join(f'{tag},{i},{n}\n' for tag,i,n in pairs).encode('ascii')
    if hashlib.sha256(canonical).hexdigest()!=ORDER_SHA:
        raise ValueError('Unexpected prompt order')
    return pairs


class Port(NamedTuple):
    kv: int
    q: int
    out: int


def port(bus,fraction,copies):
    # Deterministic row service at an absolute rate, rounded up to a full
    # clock for each row. A grant cannot bypass the tile's physical beat limit.
    def cost(size,minimum):
        return max(minimum,ceil(size*copies*fraction/bus-1e-10))
    return Port(cost(512,32),cost(256,32),cost(520,33))


class Bill(NamedTuple):
    cycles: int
    used_rows: int
    kv_rows: int
    payload_bytes: int
    ram_reads: int
    ram_writes: int
    fill_exposed: int
    overlap: int
    compute: int


def stripe(n,p,*,fixed=False):
    """Short-first eight-row Q groups, preceding KV pages then own causal page."""
    if n<1:
        raise ValueError('empty prompt')
    groups = (n+7)//8
    rows = 8*groups if fixed else n+n%2
    first = rows-8*(groups-1)
    pages = groups*(groups+1)//2
    kv = groups*first+8*(pages-groups)
    visits = rows*(rows+2)//4
    valid = rows*(rows+1)//2
    step = 32
    tail = 131+21+32
    def turn(size):
        return sum(max(0,128-r*step) for r in range(2,size,2))
    core = (visits-pages)*step+pages*tail+turn(first)+(groups-1)*turn(8)
    # Only the first page of each group overlaps Q. The remaining Q rows
    # become ready every p.q clocks. Launch only on complete slot boundaries.
    def saving(size):
        extra = max(0,(size-1)*(p.q-step))
        return (size-1)*p.q-((extra+step-1)//step)*step
    overlap = saving(first)+(groups-1)*saving(8)
    fill = kv*p.kv
    cycles = core+fill+(p.q+p.out)*rows-overlap
    # Direct K = 2*32 words/visit. Q, V, U are physical 64-bit words.
    return Bill(cycles,rows,kv,512*kv+776*rows,160*visits+32*valid,
                64*kv+32*rows+64*visits,fill,overlap,core)


def tiled(n,p,rolling=False):
    """Optimistic streaming extension to cached_array and cached_many_roll.

    Keep KV[0:6]. Reassign the final two of eight physical token banks to
    alternate read/write duties once a causal prefix exceeds eight keys.
    See check_stripe_trace.py for a separate event recurrence.
    """
    if n<1:
        raise ValueError('empty prompt')
    tiles = (n+1)//2
    visits = tiles*(n-tiles+1)
    valid = n*(n+1)//2
    initial = min(8,n)
    long = max(0,tiles-4)
    beyond = long*(n-long+1-8)
    # The first long prefix inherits both resident KV[6:8]. Subsequent
    # long prefixes refresh them during computation of keys zero to five.
    restarts = max(0,long-1)
    kv = initial+beyond+2*restarts
    fill = initial*p.kv+beyond*max(0,p.kv-115)+restarts*max(0,2*p.kv-7*115)
    overlap = 0
    if rolling:
        # Each full tile can retire one row during its final key. Its
        # successor Q follows on the same port except in the final tile.
        full = n//2
        overlap = max(0,full-1)*min(114,p.q+p.out)+min(1,full)*min(114,p.out)
    core = 115*visits+(1 if rolling else tiles)
    cycles = core+fill+n*(p.q+p.out)-overlap
    return Bill(cycles,n,kv,512*kv+776*n,64*visits+96*valid,
                64*kv+32*n+64*valid,fill,overlap,core)


def power():
    data = {}
    files = [ROOT/'asic/gated_power.csv',OUT/'stripe4_power.csv']
    if 'lean4' in DESIGNS:
        files.append(OUT/'lean4_power.csv')
    for f in files:
        for r in read(f):
            if r['design'] not in {d for d,_ in DESIGNS.values()}:
                continue
            key = r['source'],int(r['slew_ps']),int(r['incremental_wire_ff'])
            data.setdefault(key,{})[r['design']] = r
    if len(data)!=18 or any(set(v)!={d for d,_ in DESIGNS.values()} for v in data.values()):
        raise ValueError('expected all 18 matching power points for each design')
    return data


def operating(records,design,cap,dynamic_factor=1.):
    model,copies = DESIGNS[design]
    r = records[model]
    area = copies*float(r['gated_area_um2'])
    assert area<=2*float(records['cached']['gated_area_um2'])
    leak = copies*float(r['leakage_w'])*1000
    dynamic = copies*float(r['dynamic_w'])*1000*dynamic_factor
    if cap and cap<=leak:
        raise ValueError('cap below leakage')
    frac = min(1,(cap-leak)/dynamic) if cap else 1.
    return frac,leak+frac*dynamic,area


def bill_for(n,design,p):
    if design not in TILED:
        return stripe(n,p)
    return tiled(n,p,design=='rolling2')


def request_table(jobs,records):
    """Metrics for the 16 bytes/6 ns shared budget, ordered as in the two source files."""
    prices = {}
    for cap in (0,15):
        for d,(_,copies) in DESIGNS.items():
            frac,_,_ = operating(records,d,cap)
            prices[d,cap] = port(16,frac,copies)
    with (OUT/'stripe_trace_requests.csv.gz').open('wb') as fp, \
         gzip.GzipFile(filename='',mode='wb',fileobj=fp,mtime=0) as gz, \
         io.TextIOWrapper(gz,encoding='ascii',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        labels = [f'{d}_{"mw15" if cap else "full"}_cycles' for d,cap in prices]
        writer.writerow(['trace','row','tokens',*labels,'stripe4_bytes','cached_bytes',
                         'stripe4_padded8_cycles','stripe4_padded8_bytes'])
        for tag,i,n in jobs:
            padded = stripe(n,prices['stripe4',0],fixed=True)
            writer.writerow([tag,i,n,*(bill_for(n,d,p).cycles for (d,cap),p in prices.items()),
                            stripe(n,prices['stripe4',0]).payload_bytes,
                            tiled(n,prices['cached',0]).payload_bytes,padded.cycles,padded.payload_bytes])


def study(jobs,all_power):
    counts = {t:Counter(n for tag,i,n in jobs if t in (tag,'pooled'))
              for t in ('code','conv','pooled')}

    @lru_cache(None)
    def total(tag,d,p):
        acc = [0]*len(Bill._fields)
        padded = 0
        for n,k in counts[tag].items():
            bill = bill_for(n,d,p)
            for j,value in enumerate(bill):
                acc[j] += value*k
            if d not in TILED:
                padded += stripe(n,p,fixed=True).cycles*k
        return Bill(*acc),padded

    result = []
    for corner,records in sorted(all_power.items()):
        for budget in (0,15):
            for bus in BUS if corner==MAIN else (4,16):
                for tag in counts if corner==MAIN else ('pooled',):
                    metrics = {}
                    for d,(_,copies) in DESIGNS.items():
                        frac,mw,area = operating(records,d,budget)
                        p = port(bus,frac,copies)
                        cost,padded = total(tag,d,p)
                        ms = cost.cycles/(FULL*frac*copies*1000)
                        metrics[d] = dict(trace=tag,source=corner[0],slew_ps=corner[1],
                            load_ff=corner[2],cap_mw=budget,b_per_6ns=bus,design=d,copies=copies,
                            requests=sum(counts[tag].values()),tokens=sum(n*k for n,k in counts[tag].items()),
                            area_um2=area,freq_mhz=FULL*frac,mw=mw,kv_clocks=p.kv,q_clocks=p.q,
                            out_clocks=p.out,**cost._asdict(),ms=ms,energy_mj=mw*ms/1000,
                            padded8_cycles=padded if padded else '')
                    best = min(TILED,key=lambda d:metrics[d]['ms'])
                    for m in metrics.values():
                        m.update(best_tiled=best,rate_vs_best=metrics[best]['ms']/m['ms'],
                                 energy_vs_best=m['energy_mj']/metrics[best]['energy_mj'])
                        result.append(m)
    return result


def shared_bound(n,bus,frac):
    """Optimistic four-query broadcast, one KV stream.

    Share each key over four distinct positions. Grant a perfect eight-entry
    cache at every prefix, arbitrary overlap of I/O, free steering and priming.
    This is a lower time bound on this specific hypothetical schedule.
    """
    tiles = (n+3)//4
    visits = tiles*(n-2*(tiles-1))
    long = max(0,tiles-2)
    kv = min(n,8)+long*(n-8-2*(long-1))
    payload = 512*kv+776*n
    return max(115*visits,32*kv,ceil(payload*frac/bus-1e-10)),kv


def four_fraction(records,cap):
    """Apply the same power rule to one rolling four-column engine."""
    record, = [r for r in read(ROOT/'asic/gated_power.csv')
               if r['design']=='rolling'
               and (r['source'],int(r['slew_ps']),int(r['incremental_wire_ff']))==MAIN]
    assert int(record['cycles'])==1863
    assert float(record['gated_area_um2'])<=2*float(records['cached']['gated_area_um2'])
    assert record['sha256']==records['cached']['sha256']
    frac = (cap/1000-float(record['leakage_w']))/float(record['dynamic_w']) if cap else 1.
    if not frac>0:
        raise ValueError('cap below four-column leakage')
    return min(1.,frac)


def sensitivity(jobs,records,summary):
    pooled = [r for r in summary if r['trace']=='pooled' and
              (r['source'],r['slew_ps'],r['load_ff'])==MAIN]
    hist = Counter(n for _,_,n in jobs)
    result = []
    for cap in (0,15):
        twin_frac = operating(records,'two_cached',cap)[0]
        four_frac = four_fraction(records,cap)
        for bus in BUS:
            group = {r['design']:r for r in pooled if r['cap_mw']==cap and r['b_per_6ns']==bus}
            best = group[group['cached']['best_tiled']]
            shared = sum(shared_bound(n,bus,twin_frac)[0]*k for n,k in hist.items())
            shared_ms = shared/(FULL*twin_frac*1000)
            four = sum(shared_bound(n,bus,four_frac)[0]*k for n,k in hist.items())
            four_ms = four/(FULL*four_frac*1000)
            for design in group:
                if design in TILED:
                    continue
                for factor in ((.8,1.,1.2) if cap else (1.,)):
                    frac,mw,_ = operating(records,design,cap,factor)
                    p = port(bus,frac,1)
                    cycles = sum(bill_for(n,design,p).cycles*k for n,k in hist.items())
                    ms = cycles/(FULL*frac*1000)
                    result.append(dict(design=design,cap_mw=cap,b_per_6ns=bus,
                         dynamic_factor=factor,mw=mw,freq_mhz=FULL*frac,cycles=cycles,ms=ms,
                         best_tiled=best['design'],rate_vs_best=best['ms']/ms,
                         shared_bound_cycles=shared,shared_bound_ms=shared_ms,
                         rate_vs_shared_bound=shared_ms/ms,four_bound_cycles=four,
                         four_freq_mhz=FULL*four_frac,four_bound_ms=four_ms,
                         rate_vs_four_bound=four_ms/ms))
    return result


def length_groups(jobs,records):
    """At 15 mW, allow a free choice of single tiled control per request."""
    @lru_cache(None)
    def elapsed(n,design):
        frac = operating(records,design,15)[0]
        return bill_for(n,design,port(16,frac,1)).cycles/(frac*FULL)

    output=[]
    for design in DESIGNS:
        if design in TILED:
            continue
        grouped={}
        for _,_,n in jobs:
            reference=min(elapsed(n,'cached'),elapsed(n,'rolling2'))
            candidate=elapsed(n,design)
            upper=1<<max(3,(n-1).bit_length())
            grouped.setdefault(upper,[]).append((n,reference,candidate))
        for upper,rows in sorted(grouped.items()):
            reference=sum(r for _,r,_ in rows)
            candidate=sum(c for _,_,c in rows)
            output.append(dict(design=design,cap_mw=15,b_per_6ns=16,
                min_length=1 if upper==8 else upper//2+1,max_length=upper,requests=len(rows),
                faster=sum(c<r for _,r,c in rows),
                largest_nonwin=max((n for n,r,c in rows if c>=r),default=''),
                tiled_us=reference,candidate_us=candidate,ratio=reference/candidate))
    return output


if __name__=='__main__':
    jobs = requests()
    data = power()
    summary = study(jobs,data)
    save('',summary)
    save('_sensitivity',sensitivity(jobs,data[MAIN],summary))
    save('_lengths',length_groups(jobs,data[MAIN]))
    request_table(jobs,data[MAIN])
    for r in summary:
        if (r['source'],r['slew_ps'],r['load_ff'])==MAIN and r['trace']=='pooled' and r['design'] not in TILED:
            print(r['design'],r['cap_mw'],r['b_per_6ns'],r['best_tiled'],round(r['rate_vs_best'],4),round(r['ms'],2))
