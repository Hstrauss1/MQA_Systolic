"""Enumerate token identities, edge direction hazards and rival schedules."""
from collections import defaultdict
from functools import lru_cache
import unittest

from pipeline_cluster import (OUT, II, CAP, KV, Q, H, D, MUX, EXTRACT, budget,
                              capacity, inputs, schedule, run, source_offsets, read)
from pipeline_cluster_sensitivity import best_order


def replay(n,c,swap):
    """Use actual 1RW bank contents and delayed source tokens.

    Column j stores a queue of jobs (first slot, query, direction, wave id).
    No closed-form formula for link counts or key order is used here.
    """
    waves = schedule(n,c)
    jobs = [[] for _ in range(c)]
    ids = set()
    arrivals = defaultdict(list)
    offsets = list(source_offsets(waves))
    stage = central = writes = reads = 0
    for i,w in enumerate(waves):
        for j in range(w.width):
            q = w.query(j)
            assert q not in ids and 0<=q<n
            ids.add(q)
            jobs[j].append((w.launch(j),q,w.direction,i))
        for k in range(w.source_count()):
            arrivals[offsets[i]+k].append((i,k))
    assert len(ids)==n
    done = set()
    issued = [0]*n
    ends = defaultdict(list)
    latest = 0
    for j,work in enumerate(jobs):
        for i,(start,q,d,key) in enumerate(work):
            if i:
                prior = work[i-1]
                earliest = prior[0]+prior[1]+1
                assert start>=earliest and (d==0 or start==earliest)
            ends[start+q+1].append(q)
            latest = max(latest,start+q+1)
    # At most one query replacement per slot. A simultaneous finish
    # either closes the job or is an ordinary 1-row diagonal.
    assert all(len(q)==1 or t==latest for t,q in ends.items())
    def bank(e,t):
        return e^1 if swap and t%2 and (e^1)<c-1 else e
    mem = [None]*(c-1)
    staging = {}
    cursor = [0]*c
    def current(t):
        result = [None]*c
        for j,work in enumerate(jobs):
            while cursor[j]<len(work):
                first,q,d,i = work[cursor[j]]
                if t>first+q:
                    cursor[j] += 1
                    continue
                if t>=first:
                    result[j] = q,d,i
                break
        return result
    active = current(0)
    for t in range(latest):
        assert len(arrivals[t])==len({k%2 for i,k in arrivals[t]})<=2
        available = staging
        staging = {}
        for i,k in arrivals[t]:
            central += 1
            if offsets[i]==waves[i].start:
                available[i] = (i,k)
            else:
                stage += 1
                staging[i] = (i,k)
        assert len(available)<=2
        read_banks = set()
        values = [None]*c
        for j,op in enumerate(active):
            if op is None:
                continue
            q,d,i = op
            if not d or j-d not in range(c):
                token = available[i]
            else:
                e = min(j,j-d)
                b = bank(e,t)
                assert b not in read_banks
                read_banks.add(b)
                token = mem[b]
                reads += 1
            assert token==(i,issued[q])
            issued[q] += 1
            values[j] = token
            if issued[q]==q+1:
                done.add(q)
        nxt = current(t+1)
        written = set()
        occupied = set()
        for j,op in enumerate(nxt):
            if not op:
                continue
            q,d,i = op
            if not d or j-d not in range(c):
                continue
            e = min(j,j-d)
            b = bank(e,t+1)
            assert b not in occupied
            occupied.add(b)
            operand = values[j-d]
            assert operand==(i,issued[q])
            predecessor = e-d
            retain = swap and predecessor>=0 and e//2==predecessor//2 and predecessor<c-1
            if retain:
                assert bank(predecessor,t)==b and mem[b]==operand
            else:
                assert b not in written
                written.add(b)
                mem[b] = operand
                writes += 1
        active = nxt
    assert not staging and len(done)==n and issued==list(range(1,n+1))
    return latest,central,reads,writes,stage


def brute_dual(n,b0,b1):
    @lru_cache(None)
    def all_work(h):
        if h<=0:
            return {(0,0)}
        return {(h+a,b) for a,b in all_work(h-b0)} | {(a,h+b) for a,b in all_work(h-b1)}
    return min(max(pair) for pair in all_work(n))


class Checks(unittest.TestCase):
    def compare(self,n,c):
        data = run(n,4,c)
        for swap in (False,True):
            fields = ['slots','source','relay','swap_writes' if swap else 'relay','stage']
            self.assertEqual(replay(n,c,swap),tuple(data[key] for key in fields))

    def test_all_small(self):
        for c in range(2,13):
            for n in range(1,9*c+2):
                self.compare(n,c)

    def test_large_boundaries(self):
        for n,c in [(4*216,216),(3*215+1,215),(4*354+1,354)]:
            self.compare(n,c)

    def test_no_mask_and_clock(self):
        for w in II:
            ii = II[w]
            for c in (3,4,17,216,354):
                for n in (1,c-1,c,c+1,2*c-1,3*c+2,4*c,7*c+1,14050 if c>20 else 16):
                    events = []
                    data = run(n,w,c,events)
                    self.assertEqual(data['cycles'],data['startup']+data['slots']*ii+
                                     data['wait']+data['tail'])
                    self.assertEqual(data['dram_bytes'],n*(2*Q+KV))
                    for a,b in zip(events,events[1:]):
                        self.assertLessEqual(a[1],b[0])
                    self.assertEqual(sum(e[2] for e in events),data['wait'])
                    self.assertLessEqual(2*D//w,ii)
                    self.assertLessEqual(EXTRACT,ii)
                    self.assertEqual(sum(e[4] for e in events)+min(c,n),n)
                    self.assertEqual(data['active_head_keys'],n*(n+1)//2*H)

    def test_order_bound(self):
        for b in range(2,9):
            for a in (b,b+1):
                for n in range(1,9*b+1):
                    self.assertEqual(best_order(n,a,b)[0],brute_dual(n,a,b))

    @unittest.skipUnless((OUT/'compact.csv').exists(),'generate compact wave RTL first')
    def test_compact_rtl(self):
        d = run(16,4,4)
        checked = 0
        hashes = {}
        for r in read(OUT/'compact.csv'):
            if (r['tokens'],r['positions'],r['heads'])!=('16','4','1'):
                continue
            self.assertEqual(d['slots'],int(r['slots']))
            self.assertEqual(d['active_head_keys']//H,int(r['active_head_keys']))
            self.assertEqual(64*d['source'],int(r['source_reads']))
            for field in ('link_reads','link_writes'):
                self.assertEqual(64*d['relay'],int(r[field]))
            if r['protocol']=='independent' and r['stalls']=='0':
                self.assertEqual(4*32+d['slots']*II[4]+4*33,int(r['compact_cycles']))
                hashes[r['source']] = r['output_sha256']
                checked += 1
        self.assertGreater(checked,0)
        for fname in ('compact_swap','dual16'):
            path = OUT/(fname+'.csv')
            if not path.exists():
                continue
            for r in read(path):
                if (r['tokens'],r['positions'],r['heads'])!=('16','4','1'):
                    continue
                if r['protocol']!='independent' or r['stalls']!='0':
                    continue
                if r['source'] in hashes:
                    self.assertEqual(hashes[r['source']],r['output_sha256'])
                if fname=='compact_swap':
                    self.assertEqual(64*d['swap_writes'],int(r['link_writes']))
                    self.assertEqual(4*32+d['slots']*II[4]+4*33,int(r['compact_swap_cycles']))
                else:
                    ideal = best_order(16,2,2)[0]
                    self.assertEqual(ideal,int(r['slots']))
                    self.assertEqual(2*64*ideal,int(r['source_reads']))
                    self.assertEqual(4*32+ideal*II[4]+33,int(r['dual16_cycles']))

    def test_bound_tables(self):
        primary = read(OUT/'pipeline_lengths.csv')
        bounds = read(OUT/'pipeline_bounds.csv')
        self.assertEqual(len(primary),len(bounds))
        for p,b in zip(primary,bounds):
            for key in ('tokens','lanes','columns','cycles','dual'):
                self.assertEqual(p[key],b[key])
            self.assertLessEqual(int(b['best_order_kernel']),int(p['dual_kernel']))
        sens = read(OUT/'pipeline_sensitivity.csv')
        for r in read(OUT/'pipeline_summary.csv'):
            base = next(s for s in sens if s['trace']==r['trace'] and s['lanes']==r['lanes']
                        and s['control_pct']=='1.0' and s['loss']=='0')
            self.assertEqual(base['pipeline_ms'],r['pipeline_ms'])
            self.assertEqual(base['dual_ms'],r['dual_ms'])

    def test_table(self):
        hist = {r['tokens']:r for r in inputs()}
        unique = set()
        accum = defaultdict(lambda:defaultdict(int))
        for r in read(OUT/'pipeline_lengths.csv'):
            w,c,n = [int(r[k]) for k in ('lanes','columns','tokens')]
            self.assertEqual(capacity(w),c)
            self.assertTrue(budget(w,c)<=CAP<budget(w,c+1))
            self.assertLessEqual(budget(w,c)+32*w*MUX*c,CAP)
            unique.add((w,n))
            waves = schedule(n,c)
            # Sweep the full source intervals instead of iterating a
            # quadratic number of active products on the longest contexts.
            free = [0,0]
            for item,t in zip(waves,source_offsets(waves)):
                self.assertGreaterEqual(t,free[t%2])
                free[t%2] = t+item.source_count()
            area = sum(v.width*(v.q+1)+v.step*v.width*(v.width-1)//2 for v in waves)
            self.assertEqual(area,n*(n+1)//2)
            for tag in ('code','conv','pooled'):
                count = hist[n][tag]
                self.assertEqual(count,int(r[tag]))
                acc = accum[w,tag]
                acc['requests'] += count
                for f in ('cycles','dual','slots','relay','source','swap_writes','stage','dram_bytes'):
                    acc['sum_'+f] += count*int(r[f])
        self.assertEqual(len(unique),len(II)*len(hist))
        for r in read(OUT/'pipeline_summary.csv'):
            ref = accum[int(r['lanes']),r['trace']]
            for field,value in ref.items():
                self.assertEqual(value,int(r[field]))
            self.assertAlmostEqual(5*ref['sum_dual']/ref['sum_cycles'],float(r['break_even_ns']))


if __name__=='__main__':
    unittest.main()
