"""Enumerate static K mappings and replay the no-stall striped issue schedule.

Run from the repository root with Python 3.10+. Default verifies the published
table. --write regenerates that file before running the same checks.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
import csv
import io
import sys
import unittest

BASE = Path(__file__).resolve().parents[1] / 'results/stationary'
TABLE = BASE / 'stripe_permutations.csv'
PERMS = tuple(permutations(range(4)))
N_VALUES = (8, 16, 32)
MATCH = 'stripe'


@lru_cache(None)
def crossings(gap):
    """All coexisting segments across a saturated old-to-new transition."""
    active = defaultdict(list)
    for side, times in enumerate((range(-96, 1, 32), range(gap, gap+97, 32))):
        for start in times:
            for age in range(0, 128, 4):
                active[start+age].append((side, age//32))
    return {(s,t) for items in active.values() for x,s in items for y,t in items
            if x==0 and y==1}


@lru_cache(None)
def legal(gap):
    bad = crossings(gap)
    return frozenset((a,b) for a,b in product(PERMS, repeat=2)
                     if all(a[s]!=b[t] for s,t in bad))


@lru_cache(None)
def enumerate_group(last_gap):
    # Every intra-group crossing has >=4 old launches. The last transition
    # of the entire command has only 2 new launches, but at gap=96 just
    # the first can overlap any old context. No non-neighbors coexist.
    dense, last = legal(32), legal(last_gap)
    return sum((a,b) in dense and (b,c) in dense and (c,d) in last
               for a,b,c,d in product(PERMS, repeat=4))


def schedule(n, guard=0):
    """Time zero is the first lower launch. Slots are occupied without stalls."""
    launches = []
    last_q = {}
    for p in range(n//2):
        for q in range(2*p,n):
            now = launches[-1][0]+32 if launches else 0
            # Only relax dense crossings that actually share eight banks.
            if q==2*p and p%4 and n-q>=4:
                now += guard
            now = max(now,last_q.get(q,-128)+128)
            launches.append((now,p,q))
            last_q[q] = now
    return launches


def location(layout, key, word):
    group, local = divmod(key,8)
    pair, column = divmod(local,2)
    seg, w = divmod(word,8)
    if layout=='rotate':
        slot = (seg+pair)%4
    elif layout=='word_xor':
        slot = seg ^ (w%4)
    elif layout==MATCH:
        slot = seg
    else:
        raise ValueError(layout)
    return 8*group+2*slot+column, 8*pair+w


def probes(n, layout, guard=0):
    """Check every requested 64-bit word against its unreplicated fill slot."""
    mem = {location(layout,k,j):(k,j) for k in range(n) for j in range(32)}
    if len(mem)!=32*n or set(mem)!=set(product(range(n),range(32))):
        raise AssertionError('non-bijective map')
    launches = schedule(n, guard)
    requests = defaultdict(dict)
    collisions = Counter()
    for start,p,_ in launches:
        for j in range(32):
            t = start+4*j
            for k in (2*p,2*p+1):
                bank,row = location(layout,k,j)
                if mem[bank,row]!=(k,j):
                    raise AssertionError('incorrect key')
                if bank in requests[t]:
                    collisions[t]+=1
                requests[t][bank] = row
    return launches, requests, collisions


def transitions(n, launches, requests):
    """Hamming-distance inputs as histograms of consecutive 5-bit XORs.

    The first counter skips CE-low cycles. The second includes the RTL
    fallback address on disabled banks. Neither includes the fill or drain
    outside the interval from first K request through last K request.
    """
    active, pins = Counter(), Counter()
    previous = {}
    prior = None
    pos = 0
    after = {t:q for (t,_,_),(_,_,q) in zip(launches, launches[1:])}
    for t in range(max(requests)+1):
        # During Q streaming another row fills every 32 clocks. After the
        # last Q row, word_index is zero until the output drain.
        idle = 8*((pos//2)%4)+(t%8 if t<32*(n-1) else 0)
        current = [idle]*n
        for bank,row in requests.get(t,{}).items():
            if bank in previous:
                active[previous[bank]^row]+=1
            previous[bank] = current[bank] = row
        if prior is not None:
            pins.update(a^b for a,b in zip(prior,current))
        prior = current
        pos = after.get(t,pos)
    return active,pins


def cost(hist, masks):
    """Each mask's parity is one output bit of the row address."""
    return sum(count*((diff & mask).bit_count()%2)
               for diff,count in hist.items() for mask in masks)


def fit(hist):
    # The legal one- or two-input parities form a binary vector matroid.
    # The least-cost independent basis minimizes additive address toggles.
    choices = [m for m in range(1,32) if m.bit_count()<=2]
    span = {0}
    masks = []
    for mask in sorted(choices, key=lambda m:(cost(hist,[m]),m.bit_count(),m)):
        if mask not in span:
            masks.append(mask)
            span.update([s^mask for s in span])
    if len(masks)!=5 or len(span)!=32:
        raise AssertionError('rank deficient')
    return tuple(masks)


def geometry(n,layout,guard):
    launches,req,conflicts = probes(n,layout,guard)
    visits = len(launches)
    return dict(tokens=n,layout=layout,guard=guard,visits=visits,k_reads=64*visits,
                extra_clocks=launches[-1][0]-schedule(n)[-1][0],
                conflict_clocks=len(conflicts),excess_reads=sum(conflicts.values()),
                first_conflict=min(conflicts,default='')),launches,req


@lru_cache(None)
def records():
    rows = []
    for gap in (32,34,36,64,96,128):
        rows.append(dict(kind='pair',gap=gap,tried=24**2,legal=len(legal(gap))))
    for gap in (32,96):
        rows.append(dict(kind='group',gap=gap,tried=24**4,legal=enumerate_group(gap)))
    _,launches,req = geometry(8,MATCH,0)
    fitted = fit(transitions(8,launches,req)[1])
    for n in N_VALUES:
        for layout,guard in ((MATCH,0),('rotate',0),('rotate',2),('rotate',32),
                             ('word_xor',0),('word_xor',4)):
            item,launches,req = geometry(n,layout,guard)
            if item['excess_reads']:
                rows.append(dict(kind='schedule',**item))
                continue
            active,pins = transitions(n,launches,req)
            for encoding,masks in [('binary',(1,2,4,8,16)),('gray',(3,6,12,24,16)),
                                   ('fit8',fitted)]:
                rows.append(dict(kind='schedule',**item,encoding=encoding,
                                 parity_masks=' '.join(map(str,masks)),
                                 active_read_bit_changes=cost(active,masks),
                                 issue_pin_bit_changes=cost(pins,masks)))
    return rows


def render():
    rows = records()
    columns = list(dict.fromkeys(k for row in rows for k in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=columns,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


class BankTest(unittest.TestCase):
    def test_all_permutations(self):
        self.assertEqual(legal(32),{(p,p) for p in PERMS})
        for gap,choices in ((34,24),(36,1),(64,8),(96,18),(128,24)):
            self.assertEqual(len(legal(gap)),24*choices)
        self.assertEqual((enumerate_group(32),enumerate_group(96)),(24,432))

    def test_ordinary_and_shifted_commands(self):
        for n in N_VALUES:
            for layout,guard,ok in ((MATCH,0,True),('rotate',0,False),
                                    ('rotate',2,True),('rotate',32,True),
                                    ('word_xor',0,True),('word_xor',4,False)):
                item,launches,req = geometry(n,layout,guard)
                self.assertEqual(item['extra_clocks'],(3*(n//8)-1)*guard)
                self.assertEqual(item['excess_reads']==0,ok)
                self.assertEqual(item['k_reads'],sum(map(len,req.values()))+item['excess_reads'])
                for i,(t,p,q) in enumerate(launches):
                    self.assertEqual(t%2,0)
                    self.assertGreaterEqual(q,2*p)
                    if i>=4:
                        self.assertGreaterEqual(t-launches[i-4][0],128)
            self.assertEqual(geometry(n,'rotate',0)[0]['first_conflict'],32*n)

    def test_captured_geometry(self):
        for filename in ('wave_stripe4.csv','wave_lean4.csv'):
            seen=set()
            with (BASE/filename).open(newline='') as f:
                for r in csv.DictReader(f):
                    if r['stalls']!='0' or r['stream']!='1' or r['barrier']!='0':
                        continue
                    n,h=int(r['tokens']),int(r['heads'])
                    launches=schedule(n)
                    clocks=launches[-1][0]+184+h-1+65*n+32
                    self.assertEqual(int(r['cycles']),clocks)
                    self.assertEqual(int(r['k_reads']),len(launches)*64)
                    seen.add(n)
            self.assertEqual(seen,set(N_VALUES))

    def test_encodings(self):
        for n in N_VALUES:
            item,starts,req=geometry(n,MATCH,0)
            a,b=transitions(n,starts,req)
            self.assertEqual(a[0],0)
            self.assertEqual(sum(a.values()),item['k_reads']-n)
            self.assertEqual(sum(b.values()),n*max(req))
            self.assertEqual(cost(a,(3,6,12,24,16)),sum(a.values()))
            self.assertLessEqual(cost(b,fit(b)),cost(b,(1,2,4,8,16)))
        for r in records():
            if 'parity_masks' in r:
                masks=list(map(int,r['parity_masks'].split()))
                self.assertEqual(len({tuple((i&m).bit_count()%2 for m in masks)
                                      for i in range(32)}),32)

    def test_address_optimum(self):
        _,starts,req=geometry(8,MATCH,0)
        hist=transitions(8,starts,req)[1]
        # Exhaust each 5-of-15 subset. A nonzero vector in the kernel
        # witnesses an alias with address zero.
        masks=[i for i in range(1,32) if i.bit_count()<=2]
        prices={m:cost(hist,[m]) for m in masks}
        best=min(sum(prices[m] for m in combo)
                 for combo in combinations(masks,5)
                 if all(any((i&m).bit_count()%2 for m in combo)
                        for i in range(1,32)))
        self.assertEqual(best,cost(hist,fit(hist)))

    def test_saved_evidence(self):
        self.assertEqual(TABLE.read_text(),render())


if __name__=='__main__':
    if '--write' in sys.argv:
        sys.argv.remove('--write')
        TABLE.write_text(render(),encoding='ascii',newline='\n')
    unittest.main()
