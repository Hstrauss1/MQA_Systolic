"""Independent consistency checks of the common contention experiment."""
from collections import defaultdict
import unittest

from pipeline_cluster_bandwidth import (Calendar, II, OUT, Q, TAGS, capacity,
                                       fit, inputs, lead, replay, sampled, service, read)


class Checks(unittest.TestCase):
    def test_calendar(self):
        for phase in (0,257,8191):
            cal = Calendar(128,512,8192,phase)
            for t in (0,1,5000,1000000):
                self.assertEqual(cal.bus().capacity(t,t+1000),cal.shifted(t).bus().capacity(0,1000))
                self.assertGreaterEqual(cal.bus().capacity(t,t+1000),128000)

    def test_fifo_bandwidth(self):
        # Even ignoring direction changes, the aggregate channel must issue
        # every physical payload byte before the last output returns.
        for w in II:
            for cal in (Calendar(64,64),Calendar(128,512,4096,1024),Calendar(512,512)):
                for size in (1,2,4,5,7,8,12,13,215,216,354):
                    for qs,os in ((1,1),(-2,2),(-2,1)):
                        first = lead(cal.low,w,size,7,qs)
                        wait,last = service(cal,w,size,7,qs,3,os)
                        span = first+size*II[w]+wait+last
                        available = ((span-40)*cal.low if cal.low==cal.high
                                     else cal.bus().capacity(0,span-40))
                        self.assertGreaterEqual(available,size*2*Q)
                        self.assertEqual(wait%II[w],0)
                        if cal.low==512:
                            self.assertEqual(wait,0)
                        if cal.high==64 and size>=215:
                            self.assertGreater(wait,0)

    def test_monitored_cases(self):
        data = {(int(r['lanes']),int(r['tokens'])):r for r in read(OUT/'pipeline_lengths.csv')}
        for w in II:
            c,b = capacity(w),fit(w,0)
            for n in (2,c,c+1,2*c,3*c+1,4*c,max(r['tokens'] for r in inputs())):
                fast = replay(n,w,c,b,Calendar(512,512))
                slow = replay(n,w,c,b,Calendar(64,64))
                if (w,n) in data:
                    ref = data[w,n]
                    self.assertEqual(fast['pipeline'],int(ref['cycles']))
                    self.assertEqual(fast['dual'],int(ref['dual']))
                self.assertLess(fast['dual'],slow['dual'])
                self.assertLess(fast['pipeline'],slow['pipeline'])

    def test_aggregate_counts(self):
        base = {(r['lanes'],r['trace']):r for r in read(OUT/'pipeline_summary.csv')}
        data = read(OUT/'pipeline_bandwidth.csv')
        self.assertEqual(len(data),len(II)*len(TAGS)*11)
        for r in data:
            ref = base[r['lanes'],r['trace']]
            self.assertEqual(int(r['lengths']),len(inputs()))
            self.assertEqual(ref['requests'],r['weight'])
            if r['low']=='512':
                self.assertEqual(r['pipeline_cycles'],ref['sum_cycles'])
                self.assertEqual(r['dual_cycles'],ref['sum_dual'])

    def test_strata(self):
        sample = {str(r['tokens']):r for r in sampled(48)}
        sums = defaultdict(lambda:defaultdict(int))
        def key(r):
            return tuple(r[f] for f in ('lanes','low','high','period','phase'))
        for r in read(OUT/'pipeline_variable_sample.csv'):
            for t in TAGS:
                count = sample[r['tokens']][t]
                self.assertEqual(count,int(r[t]))
                acc = sums[key(r),t]
                acc['weight'] += count
                acc['pipeline_cycles'] += int(r['pipeline'])*count
                acc['dual_cycles'] += int(r['dual'])*count
        data = read(OUT/'pipeline_variable.csv')
        self.assertEqual(len(data),len(II)*len(TAGS)*9)
        for r in data:
            self.assertEqual(int(r['lengths']),len(sample))
            for k,v in sums[key(r),r['trace']].items():
                self.assertEqual(v,int(r[k]))
            self.assertEqual(int(r['weight']),sum(s[r['trace']] for s in inputs()))


if __name__=='__main__':
    unittest.main()
