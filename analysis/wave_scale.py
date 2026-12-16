"""Two-column H2 wave_array projections. See experimental/wave-scale.md."""
from collections import Counter
from itertools import product
from experiment_width import ROOT, write
from real_trace import histogram

OUT = ROOT/'results/stationary'
CAPS = (0,16,64,256)  # zero denotes ideal whole-prompt residency
SHAPES = ((1,4),(2,4),(4,4),(8,8),(16,16))
HEADS = 2


def cached(n):
    """Native short-first, two-query tiles and a fully resident KV cache."""
    tiles = (n+1)//2
    return 97*n + tiles + 115*tiles*(n-tiles+1)


def schedule(n,cap,l,w,barrier=False,h=HEADS):
    """One prompt. Split Q, carry and KV into pieces using the same boundaries."""
    if (n<1 or h<1 or l<1 or w not in (4,8,16) or 128%l or l>w
            or cap<0 or cap%2 or (cap and cap<l)):
        raise ValueError('invalid geometry')
    padded = n+n%2
    g = cap or padded
    groups = (padded+g-1)//g
    first = padded-(groups-1)*g
    # A group visits one rectangular page per earlier group, then its own
    # diagonal page. All rectangles have g >= L queries at every pass.
    pages = groups*(groups+1)//2
    reloads = first*groups+g*(pages-groups)
    visits = padded*(padded+2)//4
    passes = reloads//2
    step = 128//l
    tail = 131+h-1+21+128//w

    def diagonal_bubbles(size):
        # Even suffixes r strictly below L and strictly below size.
        turns = min((l-1)//2,size//2-1)
        return 128*turns-step*turns*(turns+1)

    bubbles = ((passes-pages)*(tail-step) if barrier else
               diagonal_bubbles(first)+(groups-1)*diagonal_bubbles(g))
    core = (visits-pages)*step + pages*tail + bubbles
    io = 65*padded + 32*reloads
    # Conditional bound for query tiling over the same groups and KV pages.
    # Grant free transfer between the 2 PEs and saved state rows at page turns.
    primes = (first+g*(pages-1))//2
    bound = io+115*visits+primes
    # QSTREAM allows issue after the group's first complete Q. Later launches
    # in this first pass arrive no faster than one 32-beat Q per head.
    stream = core+io-(padded-groups)*min(32,step)
    return dict(padded=padded,groups=groups,pages=pages,kv_rows=reloads,visits=visits,
                turn_bubbles=bubbles,compute=core,io=io,cycles=core+io,qstream_cycles=stream,
                cached=cached(n),cached_same_pages=bound,
                payload_bytes=512*reloads+776*h*padded)


def sweep(lengths):
    by_length = []
    totals = []
    for cap in CAPS:
        samples = []
        for r in lengths:
            n = r['tokens']
            row = dict(**r,cap=cap)
            for (l,w),barrier in product(SHAPES,(False,True)):
                stats = schedule(n,cap,l,w,barrier)
                samples.append((r,l,w,barrier,stats))
                if l==1 and not barrier:
                    row.update({a:stats[a] for a in ('padded','groups','pages','kv_rows',
                                'visits','io','payload_bytes','cached','cached_same_pages')})
                row[f'{"barrier" if barrier else "overlap"}_l{l}_w{w}'] = stats['cycles']
            by_length.append(row)
        for trace in ('code','conv','pooled'):
            sums = {}
            for r,l,w,barrier,stats in samples:
                count = r['code']+r['conv'] if trace=='pooled' else r[trace]
                agg = sums.setdefault((l,w,barrier),Counter())
                agg['requests'] += count
                agg['tokens'] += r['tokens']*count
                agg['faster_requests'] += count*(stats['cycles']<stats['cached'])
                for k,v in stats.items():
                    agg[k] += count*v
            for (l,w,barrier),s in sums.items():
                totals.append(dict(trace=trace,cap=cap,heads=HEADS,contexts=l,lanes=w,
                                   barrier=int(barrier),**s,
                                   cached_over_wave=s['cached']/s['cycles'],
                                   cached_over_qstream=s['cached']/s['qstream_cycles'],
                                   same_pages_over_wave=s['cached_same_pages']/s['cycles'],
                                   kv_amplification=s['kv_rows']/s['tokens'],
                                   io_fraction=s['io']/s['cycles']))
    return by_length,totals


if __name__=='__main__':
    lengths,summary = sweep(histogram())
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/'scale_lengths.csv',lengths)
    write(OUT/'scale.csv',summary)
    for r in summary:
        if r['trace']=='pooled' and not r['barrier']:
            print(f"G={r['cap']:3} L={r['contexts']:2} W={r['lanes']:2} "
                  f"cycles={r['cycles']} ratio={r['cached_over_wave']:.5f} "
                  f"KV={r['kv_amplification']:.3f} IO={r['io_fraction']:.3f}")
