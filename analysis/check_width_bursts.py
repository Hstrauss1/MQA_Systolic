"""Independent calendar, conservation and closed-form checks for width_bursts."""
from bisect import bisect_right
from collections import defaultdict
import random
import sys
import unittest

from adaptive_prefill import NAMES, SELECT, simulate
from experiment_width import Array, OUT, read
from width_bursts import (BurstChannel, Condition, Trace, LOW, HIGH, DEST, LENGTHS,
                          evaluate, geometry, compare, sensitivity)


def test_machine(t, cols=435, macs=4, ii=115, rate=512):
    return Array(tokens=t, cols=cols, heads=32, macs=macs, upper=ii,
                 bandwidth=rate, carry_mib=8, banks=16)


def spill_traffic(t, cols):
    """Conservation from the triangular query ranges, independent of plan()."""
    passes = (t+cols-1)//cols
    slots = 8*2**20//(32*130*4)
    q = (passes*t-cols*(passes-1)*passes//2) * 32*128*2
    o = t*32*128*2
    kv = t*128*4
    spilled = sum(max(t-boundary-slots,0) for boundary in range(cols,t,cols))
    return kv + q + o + 2*spilled*32*130*4


class Bursts(unittest.TestCase):
    def test_footprints_and_interval(self):
        # Flat mapped figures, in thousandths of a square micron.
        cap = 70731794*256*32
        self.assertEqual(cap,579434856448)
        self.assertLessEqual(41555584*435*32, cap)
        self.assertGreater(41555584*436*32, cap)
        self.assertEqual(test_machine(512).ii,115)
        self.assertEqual(test_machine(512,256,8,71).ii,71)
        if (OUT/'mapped.csv').is_file():
            self.assertEqual(geometry(),{'c4':(435,115), 'c8':(256,71)})

    def test_markov_run_statistics(self):
        for fraction in (1,2,3):
            c = Trace(128, fraction, 2026, True)
            while len(c.starts) < 20001:
                c.extend()
            gaps = [b-a for a,b in zip(c.starts,c.starts[1:])]
            self.assertGreaterEqual(min(gaps),1)
            for j,expected in enumerate((32*fraction,32*(4-fraction))):
                mean = sum(gaps[j::2])/10000
                self.assertLess(abs(mean/expected - 1),0.04)
            self.assertEqual(c.prefix(c.starts[-1]),
                             LOW*sum(gaps[::2]) + HIGH*sum(gaps[1::2]))

    def test_per_cycle_oracle(self):
        # Compare a slow, byte-per-cycle oracle against the jump-based solver
        # at tiny dwell times where many transfers span multiple transitions.
        rng = random.Random(42)
        for q in (1,2,3):
            c = Trace(8, q, 1991, q == 2)
            m = Array(row_bytes=256, open_cycles=3, turn_cycles=1, latency=7)
            bus = BurstChannel(m,c)
            c.prefix(200000)
            traffic = free = payload = 0
            direction = page = None
            for i in range(200):
                earliest = rng.randrange(free + 128)
                write = bool(i%3)
                offset, size = (0,512) if i==0 else (rng.randrange(1024),rng.randrange(1,1025))
                free = max(earliest, free)
                if direction is not None and direction != write:
                    free += 1
                direction = write
                chunks = {}
                for addr in range(offset//64*64,offset+size,64):
                    idx = addr//256
                    chunks[idx] = chunks.get(idx,0) + 64
                    traffic += 64
                for idx,left in chunks.items():
                    if idx != page:
                        page = idx
                        free += 3
                    while left > 0:
                        current = c.rates[(bisect_right(c.starts,free)-1)%2]
                        payload += current
                        free += 1
                        left -= current
                self.assertEqual(bus.reserve(earliest,offset,size,write),free+7)
                self.assertEqual(bus.data_capacity,payload)
                self.assertEqual(bus.read_bytes+bus.write_bytes,traffic)

    def test_paired_trace_access_order(self):
        m = test_machine(1025)
        spec = Condition('markov',4096,1,0,715)
        trace = spec.trace()
        values = [simulate(m,p,dram=spec.channel(m,trace))['cycles'] for p in (0,1,2)]
        trace2 = spec.trace()
        other = [simulate(m,p,dram=spec.channel(m,trace2))['cycles'] for p in (2,1,0)]
        self.assertEqual(values,other[::-1])
        self.assertEqual(trace.starts,trace2.starts)

    def test_train_test_exclusion(self):
        rows = []
        for trial in range(8):
            costs = {'spill':100, 'group':200, 'hybrid':300} if trial<4 else {
                'spill':500,'group':100,'hybrid':300}
            row = dict(trial=trial,tokens=2048,family='markov')
            for k in ('c4','c8'):
                costs.update(probe=104,selected='group',spill_bytes=512,spill_busy=50)
                row.update({k+'_'+key:value for key,value in costs.items()})
            rows.append(row)
        result = compare(rows)
        self.assertEqual(result['c4_policy'],'group')
        self.assertEqual(result['c4_train_policy'],'spill')
        self.assertEqual(result['c4_test_cycles'],4*500)
        self.assertEqual(result['static_ratio'],1)
        self.assertEqual(result['ties'],8)

    def test_paired_stratification(self):
        # The policy favored by each stratum differs. With fixed stratum
        # counts and paired schedules the ratio has zero sampling spread.
        rows = []
        for trial in range(16):
            slow = trial%4 == 0
            a = 2+trial
            row = dict(family='markov', first_rate=LOW if slow else HIGH,
                       c4_spill=a, c4_group=a+(6 if slow else -1), c4_hybrid=99,
                       c8_spill=3*a, c8_group=3*a+(-3 if slow else 2), c8_hybrid=80)
            rows.append(row)
        self.assertEqual(sensitivity(rows),dict(resample_p025=3,resample_p975=3))

    def test_cold_steady_state_and_trace(self):
        for rate in (128,224,320,416,512):
            m = test_machine(1025,rate=rate)
            fixed = Condition('constant',rate,0,0)
            projected = evaluate(m,fixed,None)
            for p,name in enumerate(('spill','group','hybrid')):
                baseline = simulate(m,p)
                self.assertEqual(projected[name],baseline['cycles'])
            self.assertEqual(projected['probe'],projected[projected['selected']] + SELECT)

    def test_spill_conservation_and_ragged_tails(self):
        for c,l,i in ((435,4,115),(256,8,71)):
            for t in (c-1,c,c+1,1025,2048,2049,2175,2176):
                m = test_machine(t,c,l,i)
                spec = Condition('markov',32768,3,0,2034)
                r = simulate(m,0,dram=spec.channel(m,spec.trace()))
                self.assertEqual(r['dram_bytes'],spill_traffic(t,c))
                self.assertEqual(r['tiles'],(t+c-1)//c)
                self.assertGreaterEqual(r['cycles'],(t+c-1)//c * 128)

    @unittest.skipUnless((OUT/'columns_vs_lanes.csv').is_file(),'generate width baseline first')
    def test_previous_experiment(self):
        refs = [r for r in read(OUT/'columns_vs_lanes.csv') if r['flow']=='flat'
                and r['variant']=='base' and r['tokens'] in ('512','1792','1920','2048')]
        self.assertEqual(len(refs),4)
        for row in refs:
            for c,l,i in ((435,4,115),(256,8,71)):
                m = test_machine(int(row['tokens']),c,l,i)
                r = simulate(m,0,dram=Condition('constant',512,0,0).channel(m,None))
                self.assertEqual(r['cycles'],round(float(row[f'c{l}_ms'])*200000))


def audit():
    """Optional independent audit of all completed replay rows."""
    cells = defaultdict(list)
    keys = set()
    first = {}
    for r in read(DEST/'jobs.csv'):
        key = (r['family'],r['scale'],r['low_quarters'],r['tokens'])
        assert (*key,r['trial']) not in keys
        keys.add((*key,r['trial']))
        cells[key].append(r)
        identity = (*key[:3],r['trial'])
        if identity not in first:
            if r['family']=='markov':
                low = int(r['trial'])%4 < int(r['low_quarters'])
                c = Trace(int(r['scale']),int(r['low_quarters']),int(r['seed']),low)
                assert c.rates[0] == int(r['first_rate'])
                assert c.starts[1] == int(r['first_switch'])
                c.prefix(4096)
                rates = [c.rates[(bisect_right(c.starts,t)-1)%2] for t in range(4096)]
            elif r['family']=='periodic':
                period, phase = int(r['scale']), int(r['phase'])
                assert phase == (2*int(r['trial'])+1)*period//16
                rates = [LOW if (t+phase)%period < period//2 else HIGH for t in range(4096)]
                assert rates[0] == int(r['first_rate'])
            else:
                rates = [int(r['scale'])]*4096
            # Cold first tile is always full for the tested lengths. Walk
            # each row and cycle directly, including launch and return time.
            first[identity] = {}
            for k,cols in (('c4',435),('c8',256)):
                cycle = 14
                for offset in range(0,cols*512,65536):
                    cycle += 24
                    left = min(cols*512-offset,65536)
                    while left>0:
                        left -= rates[cycle]
                        cycle += 1
                first[identity][k] = cycle+40-14
        for k,cols in (('c4',435),('c8',256)):
            t = int(r['tokens'])
            assert int(r[k+'_observed']) == first[identity][k]
            assert int(r[k+'_spill_tiles']) == (t+cols-1)//cols
            assert int(r[k+'_spill_bytes']) == spill_traffic(t,cols)
            assert int(r[k+'_spill_busy']) <= int(r[k+'_spill'])
            if r['family']=='constant':
                assert int(r[k+'_probe']) == int(r[k+'_'+r[k+'_selected']])+SELECT
    assert len(cells)==18*len(LENGTHS)
    summary = read(DEST/'summary.csv')
    assert len(summary)==len(cells)
    for r in summary:
        key = (r['family'],r['scale'],r['low_quarters'],r['tokens'])
        part = cells.pop(key)
        assert len(part) == int(r['cases'])
        assert sorted(int(v['trial']) for v in part)==list(range(len(part)))
        if r['family']=='markov':
            assert len(part)%8==0
            assert sum(int(v['first_rate'])==LOW for v in part)==len(part)*int(r['low_quarters'])//4
            assert len({v['seed'] for v in part})==len(part)
            assert 0 < float(r['resample_p025']) <= float(r['resample_p975'])
        for k in ('c4','c8'):
            sums = {p:sum(int(v[k+'_'+p]) for v in part) for p in NAMES}
            assert sums[r[k+'_policy']]==min(sums.values())==int(r[k+'_static'])
            assert LOW <= float(r[k+'_raw_mean']) <= HIGH
            if r['family']=='constant':
                assert float(r[k+'_raw_mean'])==int(r['scale'])
            if r['family']=='markov':
                m = len(part)//2
                pilot = [sum(int(v[k+'_'+p]) for v in part[:m]) for p in NAMES]
                frozen = NAMES[pilot.index(min(pilot))]
                assert int(r[k+'_test_cycles'])==sum(int(v[k+'_'+frozen]) for v in part[m:])
        assert abs(float(r['static_ratio'])*int(r['c4_static'])-int(r['c8_static'])) < 1e-5
    assert not cells
    print('Verified',len(keys),'paired jobs and',len(summary),'cells')


if __name__=='__main__':
    if sys.argv[1:]==['--audit']:
        audit()
    else:
        unittest.main()
