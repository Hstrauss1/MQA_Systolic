"""Validate original PE0 scan accounting using ordered state histories."""
from itertools import product
import unittest

from stationary_capacity import (Array, GEOMETRY, MIB, OUT, POLICIES, ROOT,
                                 account, histogram, partitions, read)


def explicit(n,hw,capacity,policy,reference=None):
    c = hw.cols
    slots = capacity//(hw.state+(policy=='tail_q')*hw.query)
    calls = carried = spilled = loads = tiles = active = peak = 0
    finished = set()
    for lo,hi in partitions(n,c,slots,policy):
        store = {}
        for k in range(0,hi,c):
            end = min(k+c,n if policy=='front' else hi)
            loads += end-k
            tiles += 1
            next_store = {}
            for q in range(max(k,lo),hi):
                calls += 1
                # Emulate the packet returned to PE0. Every KV index must
                # extend exactly the same query's ordered prefix.
                if k:
                    old,keys,digest = store.pop(q)
                    assert old==q and keys==tuple(range(k))
                    carried += 1
                else:
                    keys,digest = (), ''
                for col in range(c):
                    key = k+col
                    if key<end and key<=q:
                        keys += (key,)
                        active += 1
                if reference:
                    record = reference[q,k]
                    assert digest==record['prior_sha256']
                    digest = record['state_sha256']
                    assert int(record['last_kv'])==keys[-1]
                    assert record['action']==('finish' if q<end else 'save')
                if q<end:
                    assert q not in finished and keys==tuple(range(q+1))
                    finished.add(q)
                else:
                    next_store[q] = q,keys,digest
            assert not store
            store = next_store
            spilled += max(0,len(store)-slots)
            peak = max(peak,min(len(store),slots))
        assert not store
    assert finished==set(range(n))
    return dict(packets=calls,reinjections=carried,spill_records=spilled,active=active,
                kv_tokens=loads,tiles=tiles,peak_bytes=peak*(hw.state+(policy=='tail_q')*hw.query))


class Checks(unittest.TestCase):
    def test_all_tails(self):
        for c,slots,policy in product(range(1,9),(1,2,3,5,11),POLICIES):
            hw = Array(c,4,115,1)
            cap = slots*(hw.state+hw.query)
            for n in range(1,5*c+3):
                ref = explicit(n,hw,cap,policy)
                r = account(n,hw,cap,policy)
                self.assertEqual(ref,{k:r[k] for k in ref})
                self.assertEqual(r['active']+r['masked']+r['bubbles'],c*r['slots'])
                if policy in ('front','tail','tail_q'):
                    self.assertEqual(r['spill_records'],0)
                if policy=='front':
                    alt = account(n,hw,cap,'tail')
                    self.assertLessEqual(alt['tiles'],r['tiles'])
                    self.assertLessEqual(alt['kv_tokens'],r['kv_tokens'])

    def test_no_slots(self):
        hw = Array(4,8,71)
        self.assertEqual(account(9,hw,0,'scan')['spill_records'],6)
        self.assertEqual(account(4,hw,0,'tail')['spill_records'],0)
        with self.assertRaises(ValueError):
            account(5,hw,0,'tail')

    def test_rtl_histories(self):
        hw = Array(2,4,115,1)
        ref = account(8,hw,8*MIB,'scan')
        self.assertEqual(ref['core_cycles']+ref['install_cycles'],3016)
        for source in ('baseline','reuse'):
            prefix = {(int(r['query']),int(r['first_kv'])):r for r in read(OUT/'prefixes.csv')
                      if r['source']==source}
            self.assertEqual(len(prefix),20)
            for p in POLICIES:
                for slots in (1,3,6):
                    stats = explicit(8,hw,slots*(hw.query+hw.state),p,prefix)
                    self.assertEqual(stats['reinjections'],12)
            rows = [r for r in read(OUT/'passes.csv') if r['source']==source]
            self.assertEqual(sum(int(r['cycles']) for r in rows),3016)
            self.assertEqual(max(int(r['live_state_bytes']) for r in rows),ref['peak_bytes'])

    @unittest.skipUnless((OUT/'loop_checks.csv').exists(),'build feedback loop checks first')
    def test_sram_loop(self):
        hw = Array(2,4,115,1)
        checked = 0
        for r in read(OUT/'loop_checks.csv'):
            if int(r['stalls']) or int(r['tokens'])!=8:
                continue
            stats = account(8,hw,int(r['carry_capacity_bytes']),'tail_q')
            self.assertEqual(stats['peak_bytes'],int(r['peak_live_bytes']))
            self.assertEqual(stats['reinjections'],int(r['restored']))
            self.assertEqual(stats['packets'],int(r['states']))
            self.assertEqual(stats['core_cycles']+stats['install_cycles'],int(r['cycles']))
            traffic = sum(int(r[f+'_'+op+'_bytes']) for f in ('u','ml','q') for op in ('read','write'))
            self.assertEqual(stats['carry_bytes'],traffic)
            checked += 1
        self.assertGreater(checked,0)

    def test_full_reference(self):
        rows = read(ROOT/'results/gap/banked_bank_1.csv')
        self.assertEqual(len(rows),8238)
        for r in rows:
            w = int(r['lanes'])
            c,ii = GEOMETRY[w]
            result = account(int(r['tokens']),Array(c,w,ii),8*MIB,'scan')
            for a,b in [('slots','slots'),('tiles','tiles'),('kv_bytes','kv_bytes'),
                        ('dram_bytes','dram_bytes'),('carry_bytes','sram_bytes'),
                        ('install_cycles','kv_load_cycles')]:
                self.assertEqual(result[a],int(r[b]))
            self.assertLessEqual(result['floor512'],int(r['cycles']))

    def test_sample(self):
        raw = read(OUT/'capacity_events.csv')
        totals = {tag:sum(r[tag] for r in histogram()) for tag in ('code','conv')}
        totals['pooled'] = sum(totals.values())
        for r in read(OUT/'capacity_event_means.csv'):
            tag,bw,w = r['trace'],r['bandwidth'],int(r['lanes'])
            c,ii = GEOMETRY[w]
            part = [s for s in raw if int(s['lanes'])==w]
            self.assertEqual(sum(int(s[tag]) for s in part),totals[tag])
            for p in POLICIES:
                field = p+'_'+bw
                total = 0
                for s in part:
                    metrics = account(int(s['tokens']),Array(c,w,ii),8*MIB,p)
                    self.assertLessEqual(metrics['floor'+bw],int(s[field]))
                    total += int(s[tag])*int(s[field])
                self.assertAlmostEqual(total*5e-6/totals[tag],float(r[p+'_ms']))

    def test_ports(self):
        base = {(r['trace'],r['lanes']):r for r in read(OUT/'capacity_event_means.csv')
                if r['bandwidth']=='512'}
        rows = read(OUT/'capacity_ports.csv')
        self.assertEqual(len(rows),36)
        for r in rows:
            if (r['capacity_mib'],r['carry_B_per_clock'])==('8','256'):
                for k in ('scan_ms','tail_ms','tail_q_ms'):
                    self.assertEqual(r[k],base[r['trace'],r['lanes']][k])


if __name__=='__main__':
    unittest.main()
