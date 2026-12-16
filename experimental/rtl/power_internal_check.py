"""Small independent event tests plus audit of generated cell power CSVs."""

from collections import Counter
import csv
from itertools import permutations
import unittest

import numpy as np

from power_internal import DEST, SAMPLES, SLEWS, combinational, sequential
from power_internal_clock import costs
from power_internal_lib import (LogicPlan, PowerTable, propagated_slews,
                                read_arcs, select)
from power_pe import LIB, ROOT, read_power_lib
from liberty_paths import interpolate, library


class Events(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = read_power_lib()[1]
        cls.arcs = read_arcs({'DFF_X1','INV_X1','XOR2_X1','MUX2_X1','NAND2_X1','AOI21_X1'})

    def test_interpolation_and_clamps(self):
        table = PowerTable(np.array([1.,3.]),np.array([4.,12.]),np.array([[-2.,2.],[4.,16.]]))
        z,x,y = table.at([1.,2.,7.],[0.,6.,12.])
        np.testing.assert_allclose(z,[-2.,3.,16.])
        np.testing.assert_array_equal(x,[False,False,True])
        np.testing.assert_array_equal(y,[True,False,False])
        hidden = PowerTable(np.array([2.,4.]), np.empty(0), np.array([[1.],[4.]]))
        np.testing.assert_allclose(hidden.at([2.,3.,4.],1.)[0],[1.,2.5,4.])

    def test_real_inverter_energy_and_polarity(self):
        # Databook corner and exact corresponding local library samples.
        name = 'INV_X1'
        [arc] = self.arcs[name]
        tr, tf = arc.tables
        self.assertAlmostEqual(tr.at(tr.x[0],tr.y[0])[0], 1.846618)
        self.assertAlmostEqual(tf.at(tf.x[0],tf.y[0])[0], -0.000035)
        plan = LogicPlan(*self.lib[name][1:], [arc])
        # A falls with fastest slew, rises with slowest. ZN does the opposite.
        history = np.array([[1,0,1],[0,1,0]],np.uint8)
        slew = np.array([[tr.x[-1],tr.x[0]],[0.,0.]])
        con = {'A':np.array([0]),'ZN':np.array([1])}
        costs = combinational(plan,[arc],con,np.array([0.,tr.y[0]]),history,{30:slew})[30]
        self.assertEqual(costs['events'],2)
        self.assertEqual(costs['rise'],1)
        self.assertAlmostEqual(costs['energy_fj'],1.846618+tf.values[-1,0])

    def test_actual_inverter_slew(self):
        inst = {'INV_X1':[{'A':0,'ZN':1}]}
        slews,counts = propagated_slews(inst,np.array([1.,5.]),{0},30)
        self.assertEqual(counts['lookups'],2)
        for edge in (0,1):
            arc = library(LIB,set(inst))['INV_X1'][1]['ZN'][1][0]
            expected = interpolate(arc[2][edge][1],0.03,5.,Counter())[0]
            self.assertAlmostEqual(slews[1,edge],expected)

    def test_ambiguous_and_missing_arcs_fail(self):
        arcs = self.arcs['INV_X1']
        for candidates in ([], arcs+arcs):
            with self.assertRaises(ValueError):
                select(candidates,'ZN','A',dict(A=1))

    def test_exhaustive_last_transition(self):
        # Enumerate input permutations explicitly, independent of the DP.
        for kind, fn in [('NAND2_X1',lambda p:not(p['A1'] and p['A2'])),
                         ('MUX2_X1',lambda p:p['B'] if p['S'] else p['A']),
                         ('XOR2_X1',lambda p:p['A'] ^ p['B']),
                         ('AOI21_X1',lambda p:not(p['A'] or (p['B1'] and p['B2'])))]:
            arcs = self.arcs[kind]
            plan = LogicPlan(*self.lib[kind][1:],arcs)
            n = len(plan.inputs)
            states = [{p:(x>>j)&1 for j,p in enumerate(plan.inputs)} for x in range(1<<n)]
            np.testing.assert_array_equal(plan.truth, list(map(fn,states)))
            for a,old in enumerate(states):
                for b,new in enumerate(states):
                    start, stop = plan.start[(a<<n)+b:(a<<n)+b+2]
                    if fn(old)==fn(new):
                        self.assertEqual(start,stop)
                        continue
                    weights = Counter()
                    for order in permutations([p for p in old if old[p]!=new[p]]):
                        state = old.copy()
                        for pin in order:
                            before = state.copy()
                            state[pin] = new[pin]
                            if fn(before)!=fn(state):
                                arc = select(arcs,plan.output,pin,before)
                                last = arc, before[pin], fn(before)
                        weights[last] += 1
                    got = {(plan.arc[i],plan.in_edge[i],plan.out_edge[i]):plan.weight[i]
                           for i in range(start,stop)}
                    self.assertEqual(set(got),set(weights))
                    for key in weights:
                        self.assertAlmostEqual(got[key],weights[key]/sum(weights.values()))

    def test_conditional_mux_and_xor(self):
        arcs = self.arcs['MUX2_X1']
        k = select(arcs,'Z','S',dict(A=0,B=1,S=0))
        self.assertEqual(arcs[k].when,'!A & B')
        with self.assertRaises(ValueError):
            select(arcs,'Z','S',dict(A=1,B=1,S=0))
        arcs = self.arcs['XOR2_X1']
        k = select(arcs,'Z','B',dict(A=1,B=0))
        self.assertEqual(arcs[k].when,'A')
        self.assertAlmostEqual(arcs[k].tables[1].values[0,0], -0.000317)

    def test_dff_hidden_and_output_edges(self):
        arcs = self.arcs['DFF_X1']
        con = {k:np.array([i]) for i,k in enumerate(('CK','D','Q','QN'))}
        # At the rising edge D=1 and Q=0. D then returns to 0. Below-min
        # slew and load deliberately test interpolation at the first entry.
        history = np.array([[0,0],[1,0],[0,1],[1,0]],np.uint8)
        rows = sequential(arcs,con,np.zeros(4),history,{30:np.zeros((4,2))})[30]
        self.assertEqual(rows['CK_high']['events'],2)
        self.assertAlmostEqual(rows['CK_high']['energy_fj'],0 + 7.580013)
        self.assertAlmostEqual(rows['CK_low']['energy_fj'],0 + 4.265302)
        self.assertAlmostEqual(rows['D_high']['energy_fj'],0.649761)
        self.assertAlmostEqual(rows['D_low']['energy_fj'],4.225775)
        self.assertAlmostEqual(rows['Q']['energy_fj'],4.357977)
        self.assertAlmostEqual(rows['QN']['energy_fj'],4.357973)
        self.assertEqual(rows['Q']['rise'],1)
        self.assertEqual(rows['QN']['rise'],0)

    def test_idle_dff_still_consumes_clock_energy(self):
        arcs = self.arcs['DFF_X1']
        con = {k:np.array([i]) for i,k in enumerate(('CK','D','Q','QN'))}
        history = np.array([[0,0],[0,0],[0,0],[1,1]],np.uint8)
        rows = sequential(arcs,con,np.ones(4),history,{30:np.zeros((4,2))})[30]
        self.assertEqual(rows['Q']['events'],0)
        self.assertEqual(rows['D_high']['events'],0)
        self.assertAlmostEqual(rows['CK_high']['energy_fj'],2.441622+4.497803)

    def test_clock_bounds(self):
        data = costs()
        self.assertEqual(len(data),8)
        self.assertEqual(sum(r['held'] for r in data),4)
        self.assertEqual(sum(r['stationary'] for r in data),2)
        self.assertAlmostEqual(data[0]['ck_pin_fj'],0.949653*1.1**2)
        self.assertAlmostEqual(data[0]['ck_total_fj'],8.203465665)
        self.assertAlmostEqual(data[-1]['ck_total_fj'],8.162205036)


class Results(unittest.TestCase):
    def test_standalone(self):
        self.reconcile(('c1','c4','c8','c16'))

    def test_linked(self):
        self.reconcile(('link4','link8'))

    @unittest.skipUnless((DEST/'quiet4.csv').exists(), 'optional isolation mapping')
    def test_quiet(self):
        self.reconcile(('quiet4',))

    def reconcile(self, designs):
        for design in designs:
            with (DEST/(design+'.csv')).open(newline='') as f:
                rows = list(csv.DictReader(f))
            with (DEST/(design+'_parts.csv')).open(newline='') as f:
                detail = list(csv.DictReader(f))
            self.assertEqual(len(rows),len(SAMPLES)*len(SLEWS))
            if design.startswith(('link','quiet')):
                self.assertEqual({(int(r['keys']),int(r['seed']),int(r['mask']),int(r['slew_ps'])) for r in rows},
                                 {(12,312,m,ps) for m in (0,1) for ps in SLEWS})
                baseline = ROOT/'results/linked'/f'{design}_power.csv'
                if baseline.exists():
                    with baseline.open(newline='') as f:
                        original = {r['mask']:r for r in csv.DictReader(f)}
                    for row in rows:
                        self.assertAlmostEqual(float(row['base_pj']),
                                               float(original[row['mask']]['subtotal_pj_per_key']))
                        if row['slew_ps']=='30':
                            events = int(row['registers'])*int(row['cycles_per_key'])
                            ck_pin = float(original[row['mask']]['clock_pin_pj'])
                            self.assertAlmostEqual(ck_pin*1000/events,0.949653*1.1**2)
                            average = (float(row['ck_internal_pj'])+ck_pin)*1000/events
                            ck_range = [r['ck_total_fj'] for r in costs()]
                            self.assertLessEqual(min(ck_range),average)
                            self.assertGreaterEqual(max(ck_range),average)
            else:
                self.assertEqual({(int(r['keys']),int(r['seed']),int(r['slew_ps'])) for r in rows},
                                 {(k,s,ps) for k,s in SAMPLES for ps in SLEWS})
            for r in rows:
                keys = int(r['keys'])
                parts = [d for d in detail if d['keys']==r['keys'] and d['slew_ps']==r['slew_ps']
                         and d.get('mask') == r.get('mask')]
                normal = [d for d in parts if not d['category'].endswith('_low')]
                late = [d for d in parts if not d['category'].endswith('_high')]
                ck = [d for d in normal if d['category']=='CK_high']
                self.assertEqual(sum(float(d['events']) for d in ck),2*keys*int(r['cycles_per_key'])*int(r['registers']))
                self.assertEqual(sum(float(d['events']) for d in normal),float(r['events']))
                for subset,field in [(normal,'subtotal_pj'),(late,'low_phase_pj')]:
                    energy = sum(float(d['energy_fj']) for d in subset)/1000/keys
                    self.assertAlmostEqual(float(r['base_pj'])+energy,float(r[field]))
                self.assertLessEqual(float(r['min_arc_pj']),float(r['subtotal_pj']))
                self.assertGreaterEqual(float(r['max_arc_pj']),float(r['subtotal_pj']))


if __name__ == '__main__':
    unittest.main()
