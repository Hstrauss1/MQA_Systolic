"""Independent circular bank and ordered key replay, plus trace accounting."""
import csv
import unittest
from collections import defaultdict
from itertools import product

from cluster_dual import run_dual
from cluster_fused import dual_fused, pair_fused, turnover
from cluster_trace import (OUT, TAGS, CAP, D, H, II, Q, KV, LOCAL, SRAM, SIZES,
                           area, fit, pair_counts, pair_time, inputs, read)
from gap_dual import dual


def replay(n,c,k,fused=False):
    # Build tiles from the end, then walk the actual source and FIFO
    # transactions. Each tap returns the old word before a write.
    todo = list(range(n))
    pairs = []
    while todo:
        pairs.append(todo[-2*c:])
        del todo[-2*c:]
    seen = [0]*n
    prefix = wave = parity = reads = writes = slots = 0
    def take(q,key):
        assert seen[q]==key and 0<=key<=q
        seen[q] += 1
    for pair in reversed(pairs):
        if len(pair)<=c:
            for key in pair:
                prefix += 1
                slots += 1
                for q in pair[key:]:
                    take(q,key)
            continue
        front = pair[:-c]
        back = pair[:-c-1:-1]
        sections = defaultdict(list)
        for index in range(1,c):
            sections[index//k].append(index)
        ptr = dict.fromkeys(sections,0)
        banks = {i:[None]*len(js) for i,js in sections.items()}
        staged = front[0]%2==int(fused)
        source = None
        slot = 0
        while seen[back[0]]<=back[0]:
            keys = [None]*c
            current = slot-front[0]-2+int(fused)+int(staged)
            if slot<=front[-1]:
                prefix += 1
                for q in front:
                    if slot<=q:
                        take(q,slot)
            if 0<=current<=back[0]:
                wave += 1
                if slot<=front[-1]:
                    assert slot%2 != current%2
                if staged:
                    keys[0],source = source,current
                    parity += 1
                else:
                    keys[0] = current
            elif staged:
                keys[0],source = source,None
            for i,js in sections.items():
                for d,j in enumerate(js,1):
                    val = banks[i][(ptr[i]-d)%len(js)]
                    if val is not None:
                        keys[j] = val
                        reads += 1
            for j,q in enumerate(back):
                if keys[j] is not None:
                    if j<len(front):
                        assert seen[front[j]]==front[j]+1 and slot>=front[j]+2-int(fused)
                    take(q,keys[j])
            for i,js in sections.items():
                value = keys[js[0]-1]
                if value is not None and value<=back[js[0]]:
                    banks[i][ptr[i]] = value
                    ptr[i] = (ptr[i]+1)%len(js)
                    writes += 1
            slot += 1
            slots += 1
            assert slot <= 2*n+2
    assert seen==list(range(1,n+1))
    return dict(prefix=prefix,wave=wave,stage_rw=parity,queue_reads=reads,
                queue_writes=writes),slots


class Checks(unittest.TestCase):
    def test_slots_and_fifo(self):
        for c in range(2,10):
            for k,n in product(range(2,c+1),range(1,6*c+2)):
                self.compare(n,c,k)
        for c,k in [(354,4),(216,2),(215,8)]:
            self.compare(c+1,c,k)
            self.compare(2*c+3,c,k)

    def compare(self,n,c,k):
        ref,slots = replay(n,c,k)
        predicted = pair_counts(n,c,k)
        self.assertEqual(ref,{f:predicted[f] for f in ref})
        for w in II:
            p = pair_time(n,w,c)
            self.assertEqual(slots,p['pair_slots'])
            self.assertEqual(p['paired'],p['cold']+p['pair_launch']+p['pair_io']+slots*II[w])

    def test_1rw_and_ports(self):
        for w,ii in II.items():
            beats = D//w
            self.assertLessEqual(2*beats,ii)
            self.assertLessEqual(beats+Q//LOCAL,ii)
            self.assertLessEqual(beats+33,ii)
            self.assertLessEqual(2*33,ii)
            # K0 is primed, V0 follows the last K beat. No same-address
            # or same-stripe read and write even for contiguous beats.
            for i in range(2*beats-1):
                self.assertNotEqual(i%2,((i+1)%beats)%2)
            self.assertEqual(beats*4*w,KV)

    def test_dual(self):
        for w,b in product(II,(2,3,7,108,178)):
            for n in (*range(1,45),b+1,2*b+1,7*b-1,14050 if b>10 else 80):
                self.assertEqual(dual(n,w,b)[0],run_dual(n,w,2*b,False)['dual'])
                for cols in (2*b,2*b+1):
                    trace = []
                    d = run_dual(n,w,cols,True,trace)
                    self.assertGreaterEqual(d['dual'],d['dual_floor'])
                    last = 0
                    for a,z in sorted((a,z) for _,_,_,a,z in trace):
                        self.assertEqual(a,last)
                        self.assertLessEqual(z-a,cols-b)
                        last = z
                    self.assertEqual(n,last)
                    self.assertEqual(sum(z for _,_,_,_,z in trace),d['dual_source'])
                    for prev,cur in zip(trace,trace[1:]):
                        if prev[1]>cur[0]:
                            self.assertEqual(prev[:3],cur[:3])
                            self.assertEqual(cur[2],2)

    def test_small_rtl(self):
        paths = [p for p in OUT.glob('rtl*.csv') if p.is_file()]
        if not paths:
            self.skipTest('generate small cluster RTL comparison')
        tested = set()
        for path in paths:
            for r in read(path):
                if 'cluster_reads' not in r:
                    continue
                w,c,k,n,h = [int(r[f]) for f in ('lanes','positions','cluster_size','tokens','heads')]
                if n!=2*c:
                    continue
                p = pair_counts(n,c,k,False)
                active = n*(n+1)//2*h
                self.assertEqual(active,int(r['active_head_keys']))
                self.assertEqual(II[w],int(r['interval']))
                for name,field in [('cluster_reads','queue_reads'),('cluster_writes','queue_writes'),
                                   ('paired_link_writes','raw_chain_writes'),('cache_reads','pair_source')]:
                    self.assertEqual(64*p[field],int(r[name]))
                self.assertEqual(64*n,int(r['cache_writes']))
                if int(r['stalls'])==0:
                    self.assertEqual(96*active,int(r['pe_reads']))
                    self.assertEqual(64*active+32*n*h,int(r['pe_writes']))
                    clocks = n*D//int(r['pairs_per_beat'])+c*(D//w+33)+1+(n+2)*II[w]
                    self.assertEqual(clocks,int(r['cycles']))
                tested.add((w,c,k))
        self.assertIn((4,4,2),tested)

    def test_fused_slots_and_banks(self):
        for c in range(2,10):
            for k,n in product(range(2,c+1),range(1,6*c+2)):
                stats,slots = replay(n,c,k,True)
                old = pair_counts(n,c,k)
                for field in ('prefix','wave','queue_reads','queue_writes'):
                    self.assertEqual(stats[field],old[field])
                self.assertEqual(stats['stage_rw'],old['wave']-old['stage_rw'])
                self.assertEqual(pair_fused(n,4,c)['pair_fused_slots'],slots)
        # W8 upper and lower pairs of banks are emitted in separate phases.
        # Check 1RW on both the outgoing last and incoming first key.
        accesses = set()
        def touch(t,indices):
            for bank in indices:
                self.assertNotIn((t,bank),accesses)
                accesses.add((t,bank))
        for launch in (0,71):
            for j in range(16):
                touch(launch+j,(0,1))             # Q reads
                touch(launch+39+2*j,range(4))     # U writes
        for j in range(16):
            touch(17 if j==0 else 34+2*j,range(4))
            touch(18+j,(0,1))                    # Q replacement
            touch(71+j,(2,3))                    # drain high words
            touch(71+16+j,(0,1))                 # drain low words
        if (OUT/'rtl_fused.csv').exists():
            rows = [r for r in read(OUT/'rtl_fused.csv')
                    if r['protocol']=='independent' and int(r['stalls'])==0]
            self.assertTrue(rows)
            for r in rows:
                self.assertEqual(int(r['cycles']),128+9*II[4]+4*33)
            if (OUT/'dual_rtl_fused.csv').exists():
                dual = [r for r in read(OUT/'dual_rtl_fused.csv')
                        if r['design']=='dual_fused' and int(r['stalls'])==0]
                self.assertTrue(dual)
                for r in dual:
                    self.assertEqual(int(r['cycles']),128+10*II[4]+33)
                    self.assertEqual(int(r['live_pe_keys']),36)
                    for name,start in [('launch_a',64),('launch_b',128)]:
                        self.assertEqual(list(map(int,r[name].split())),
                                         [start+j*II[4] for j in range(10)])
                outputs = {r['source']:r['state_sha256'] for r in rows}
                for r in dual:
                    if r['source'] in outputs:
                        self.assertEqual(outputs[r['source']],r['output_sha256'])

    def test_fused_dma(self):
        for w in II:
            for m,q,o,rev in product(range(1,17),range(8),range(8),(False,True)):
                head,tail = turnover(w,m,q,o,rev)
                self.assertGreater(tail,0)
            for cols in (4,5,216,217,354,356):
                for n in (1,2,3,cols-1,cols,cols+1,3*cols,6*cols+1,14050 if cols>5 else 57):
                    events = []
                    r = dual_fused(n,w,cols,events)
                    self.assertGreaterEqual(r['dual'],r['dual_init']+r['dual_kernel'])
                    ends = [0,0]
                    bus = 0
                    for i,(start,stop,lane,a,b,launch) in enumerate(events):
                        if start<bus:
                            self.assertEqual(i,len(events)-1)
                            self.assertEqual((start,stop),events[-2][:2])
                            self.assertNotEqual(lane,events[-2][2])
                        self.assertGreaterEqual(launch,ends[lane])
                        ends[lane] = launch+b*II[w]
                        self.assertLessEqual(ends[lane],stop)
                        bus = stop
                    self.assertEqual(r['dual'],bus+r['dual_init'])

    def test_fused_summary(self):
        rows = read(OUT/'trace_fused_lengths.csv')
        self.assertEqual(len(rows),2*len(inputs()))
        for r in read(OUT/'trace_fused_summary.csv'):
            if r['case']!='fused':
                continue
            part = [x for x in rows if x['lanes']==r['lanes']]
            def total(f):
                return sum(int(x[f])*int(x[r['trace']]) for x in part)
            self.assertEqual(total('paired'),int(r['pair_cycles']))
            self.assertEqual(total('dual'),int(r['dual_cycles']))
            self.assertAlmostEqual(5*total('dual')/total('paired'),float(r['break_even_ns']))

    def test_tables(self):
        hist = {r['tokens']:r for r in inputs()}
        summary = {(int(r['lanes']),int(r['k']),r['trace']):r
                   for r in read(OUT/'trace_summary.csv')}
        self.assertEqual(len(summary),len(TAGS)*len(SIZES)*len(II))
        sums = defaultdict(lambda:defaultdict(int))
        unique = set()
        with (OUT/'trace_lengths.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                w,k,c,b,n = [int(r[x]) for x in ('lanes','k','columns','dual_columns','tokens')]
                unique.add((w,k,n))
                self.assertEqual((fit(w,k),fit(w,0)),(c,b))
                self.assertTrue(area(w,c,k)<=CAP<area(w,c+1,k))
                self.assertLessEqual(int(r['pair_peak_scratch']),SRAM)
                self.assertEqual(n*(2*Q+KV),int(r['dram_bytes']))
                self.assertEqual(n*(n+1)//2*H,int(r['active_head_keys']))
                for design in ('pair','dual'):
                    self.assertGreaterEqual(int(r[design+'_spare_column_keys']),0)
                    for op,word in [('reads','rd64'),('writes','wr64')]:
                        self.assertEqual(int(r[design+'_token_'+op])*64,int(r[design+'_kv_'+word]))
                for tag in TAGS:
                    count = hist[n][tag]
                    self.assertEqual(int(r[tag]),count)
                    acc = sums[w,k,tag]
                    acc['requests'] += count
                    for metric in ('paired','dual','queue_reads','queue_writes','pair_scratch_bytes',
                                   'dual_scratch_bytes','active_head_keys','dram_bytes'):
                        acc['sum_'+metric] += count*int(r[metric])
        self.assertEqual(len(unique),len(hist)*len(II)*len(SIZES))
        for key,totals in sums.items():
            ref = summary[key]
            for field,num in totals.items():
                self.assertEqual(num,int(ref[field]))
            ratio = totals['sum_dual']/totals['sum_paired']
            self.assertAlmostEqual(5*ratio,float(ref['break_even_ns']))
            self.assertAlmostEqual(100*(ratio-1),float(ref['power_headroom_pct']))


if __name__=='__main__':
    unittest.main()
