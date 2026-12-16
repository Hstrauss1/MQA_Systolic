"""Tests for the research report using archived results and no toolchain."""
import sys
import unittest

from causal_bound import triangle, idle, floor, slots
from cluster_comparison import OUT, ROOT, PAIRS, collect, compare, read, reference
from mobile_budget import MODELS, TASKS, budget, mobile_schedules
from pipeline_cluster import schedule


class Report(unittest.TestCase):
    def test_tail_identity(self):
        for c in range(1,40):
            for n in range(1,12*c+1):
                actual=schedule(n,c)[-1].start+n
                self.assertEqual(actual,slots(n,c))
                self.assertGreaterEqual(actual,floor(n,c))
                self.assertEqual(idle(n,c),idle(n+2*c,c))
                if n%(2*c)==0:
                    self.assertEqual(actual*c,triangle(n))

    def test_workload_identity(self):
        data=read(OUT/'pipeline_lengths.csv')
        for w in (4,8):
            rows=[r for r in data if int(r['lanes'])==w]
            self.assertEqual(len(rows),4119)
            for k in ('code','conv','pooled'):
                row=next(r for r in read(OUT/'causal_bound.csv')
                         if r['trace']==k and int(r['lanes'])==w)
                count=sum(int(r['slots'])*int(r[k]) for r in rows)
                active=sum(triangle(int(r['tokens']))*int(r[k]) for r in rows)
                self.assertEqual(int(row['slots']),count)
                self.assertAlmostEqual(float(row['occupancy_pct']),100*active/(count*int(row['columns'])))

    def test_matches(self):
        for a,b in PAIRS:
            self.assertEqual(reference(a)[1],reference(b)[1])
        for a,b in [('gated_compact','gated_compact_swap'),('gated_compact','gated_compact_direct')]:
            self.assertEqual(reference(a),reference(b))

    def test_common_budget(self):
        energy,physical=collect()
        seen=0
        for method,data in [('gated',energy),('spef',physical)]:
            for a,b in PAIRS:
                if a not in data or b not in data:
                    continue
                r=compare(data[a],data[b],method)
                for t,name in [('reference',a),('candidate',b)]:
                    leak=float(data[name]['leakage_w'])*1000
                    p=leak+(r[t+'_mw']-leak)*r[t+'_mhz']*6/1000
                    self.assertAlmostEqual(r['cap_mw'],p)
                    self.assertLessEqual(r[t+'_mhz'],1000/6+1e-8)
                    if r['core_um2']:
                        self.assertLessEqual(r[t+'_area_um2'],r['core_um2'])
                self.assertAlmostEqual(r['capped_rate'],r['reference_us']/r['candidate_us'])
                seen+=1
        self.assertGreaterEqual(seen,7)

    def test_four_head_margin(self):
        energy,_=collect()
        a,b=energy['gated_h4_dual'],energy['gated_h4_direct']
        result=compare(a,b,'gated')
        self.assertAlmostEqual(result['capped_gain_pct'],0.38,places=2)
        self.assertEqual(int(b['reads'])-int(a['reads']),3712)
        self.assertEqual(b['writes'],a['writes'])
        leak=float(b['leakage_w'])
        limit=leak+(result['cap_mw']/1000-leak)*int(a['cycles'])/int(b['cycles'])
        self.assertAlmostEqual(limit*1000-result['candidate_mw'],0.389,places=3)
        tied=dict(b,baseline_w=limit,reuse_w=limit)
        self.assertAlmostEqual(compare(a,tied,'gated')['capped_rate'],1)

    def test_mobile(self):
        for name,m in MODELS.items():
            for task in TASKS:
                small=budget(name,task,8)
                full=budget(name,task,16)
                self.assertEqual(small['kv_mib']*2,full['kv_mib'])
                self.assertLess(small['warm_gmac'],small['cold_gmac'])
                for row in mobile_schedules(name,task):
                    n,c,p=row['prompt'],row['columns'],row['cached']
                    self.assertEqual(sum(range(p+1,n+1)),c*row['wave_slots'])
                    self.assertEqual(sum(range(p+c//2,n+1,c//2)),2*row['dual_slots'])

    def test_skip_unused_bits_only(self):
        path=ROOT/'experimental/asic'
        sys.path.insert(0,str(path))
        try:
            from physical_netlist import strip_dead_aliases
        finally:
            sys.path.pop(0)
        a="  wire [2:0] req;\n  assign req[1] = 1'bx;\n"
        b="  wire [31:0] \\u.tmp ;\n  assign \\u.tmp [31] = 1'bx;\n"
        self.assertEqual(strip_dead_aliases(a+b+"  assign x = req[0];\n")[1],2)
        for extra in ('req','req[1]','req[2:0]',r'\u.tmp [31]'):
            with self.assertRaises(ValueError):
                strip_dead_aliases(a+b+f'  assign y = {extra};\n')


if __name__=='__main__':
    unittest.main()
