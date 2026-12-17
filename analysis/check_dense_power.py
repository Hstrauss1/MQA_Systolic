"""Cross-check phase totals, memory prices, and the five routed input archives."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import unittest

import clocked_budget as cb
import dense_power as dp
import traffic_energy as te
from native_report import gated_layouts

ROOT=Path(__file__).resolve().parents[1]
CASES=dp.NAMES+('paired2',)


class PhaseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.power=cb.load()
        cls.phases=dp.phases()

    def test_partition(self):
        for source in ('baseline','reuse'):
            rows={r['phase']:r for r in cb.read(cb.OUT/'phase_lean4.csv') if r['source']==source}
            parts=[rows[k] for k in ('fill','first_q','issue','output')]
            self.assertEqual([int(r['start']) for r in parts],[0,256,288,1144])
            for field in ('cycles','ram_pulses','dff_pulses'):
                self.assertEqual(sum(int(r[field]) for r in parts),int(rows['whole'][field]))
            self.assertEqual(int(rows['late']['ram_pulses']),128*9)
            # Per-slice DFF probabilities need not sum exactly to the pooled estimate.
            a=sum(float(r['dynamic_pj'])*int(r['cycles']) for r in parts)
            b=1408*float(rows['whole']['dynamic_pj'])
            self.assertTrue(math.isclose(a,b,rel_tol=1e-3))

    def test_traffic(self):
        # Sum descending key prefixes independently for each group size.
        for size in (2,3,4,6,8,16,22):
            total=0
            for n,k in cb.hist().items():
                filled=min(8,n)+sum(t-8 for t in range(n,8,-size))
                total+=k*(776*n+512*filled)
            self.assertEqual(te.traffic_at(size),total)
        self.assertEqual(te.traffic()[:3],(60505671906,1357601517524,3914074713760))

    def test_frequencies(self):
        useful,clocks,volume,_,_=te.traffic()
        for r in cb.read(cb.OUT/'clocked_traffic.csv'):
            src=r['source']
            rec=self.power[src,30,0]
            energy=dict(dp.profiles(self.phases[src]))[r['profile']]
            for wave in (True,False):
                d='lean4' if wave else r['control']
                copies=1 if wave else int(r['copies'])
                t=float(r['lean4_ms' if wave else 'ideal_ms'])*1000
                payload=volume if wave else int(r['control_bytes'])
                cycles=clocks if wave else useful*115/dp.WIDTH[d]
                mhz=cycles/t/copies
                mw=copies*float(rec[d]['leak_mw'])+(energy[d]*cycles+8*payload*float(r['pj_bit']))/t/1000
                self.assertLessEqual(mw,15+1e-8)
                self.assertLessEqual(mhz,cb.FULL+1e-8)
                self.assertLessEqual(payload/t,16*cb.FULL+1e-8)
                self.assertTrue(min(abs(mw-15),abs(mhz-cb.FULL),abs(payload/t-16*cb.FULL))<1e-7)
            self.assertAlmostEqual(float(r['rate']),float(r['ideal_ms'])/float(r['lean4_ms']))

    def test_ledger(self):
        for label,fn,n in [('dense',dp.run,18),('traffic',te.run,468),('expanded',te.expanded,234)]:
            saved=cb.read(cb.OUT/f'clocked_{label}.csv')
            self.assertEqual(len(saved),n)
            rows=list(fn())
            self.assertEqual(len(rows),n)
            for a,b in zip(saved,rows):
                self.assertEqual(a.keys(),b.keys())
                for k,v in b.items():
                    if isinstance(v,float):
                        self.assertTrue(math.isclose(float(a[k]),v,rel_tol=1e-9,abs_tol=1e-10))
                    else:
                        self.assertEqual(a[k],str(v))

    def test_physical_inputs(self):
        path=ROOT/'experimental/asic/netlists'
        for case in CASES:
            info=json.loads((path/f'cg_{case}.json').read_bytes())
            net=gzip.decompress((path/f'cg_{case}.v.gz').read_bytes())
            self.assertEqual(hashlib.sha256(net).hexdigest(),info['sha256'])
            self.assertEqual(info['reimported_graph'],info['replicated_graph'])
            r=self.power[cb.MAIN][case]
            self.assertEqual(net.count(b'  CLKGATE_X1 '),int(r['replicated_icgs'])+int(r['macros']))
            self.assertEqual(net.count(b'  DFF_X1 '),int(r['dffs']))
            self.assertLessEqual(info['max_fanout'],24)
            meta=json.loads((cb.OUT.parent/f'asic/icg_{case}_map.json').read_bytes())
            self.assertEqual(meta['netlist'],info['source_sha256'])

    def test_report_guards(self):
        self.assertIn('Awaiting',gated_layouts({}))
        # Synthetic rows only exercise admission and arithmetic. Never saved.
        fixture={}
        for case in CASES:
            info=json.loads((ROOT/f'experimental/asic/netlists/cg_{case}.json').read_bytes())
            r=self.power[cb.MAIN][case]
            fixture['cg_'+case]=dict(area_um2=r['area_um2'],leakage_w=float(r['leak_mw'])/1000,
                setup_ns=0,hold_ns=0,unconstrained=str(info['mask_bit_ties']+info['output_ties']))
        self.assertIn('page_late',gated_layouts(fixture))
        fixture['cg_lean4']['hold_ns']=-.01
        self.assertIn('unresolved',gated_layouts(fixture))


if __name__=='__main__':
    unittest.main()
