"""Independent quick checks for the workload loops and comparison arithmetic."""
import unittest
import csv

from benchmark_activations import dense, reference, tiled, np
from hybrid_bound import cutoff
from speedups import historical, evaluate, OUT


class AttentionTests(unittest.TestCase):
    def test_causal_boundary_and_tail(self):
        rng=np.random.default_rng(48013)
        for n in (1,127,128,129,259):
            q,k,v=[rng.normal(size=shape).astype('f2').astype('f4')
                   for shape in ((3,n,128),(n,128),(n,128))]
            ref=np.stack([reference(q[:,i],k[:i+1],v[:i+1]) for i in range(n)],axis=1)
            a,b=tiled(q,k,v),tiled(q,k,v,kv_outer=True)
            np.testing.assert_array_equal(a,b)
            for out in (a,dense(q,k,v)):
                np.testing.assert_allclose(out,ref,atol=5e-6,rtol=1e-5)

    def test_late_large_key_cannot_change_earlier_queries(self):
        q=np.ones((2,193,128),dtype='f4')
        k=np.zeros((193,128),dtype='f4')
        v=np.arange(193,dtype='f4')[:,None]*np.ones((1,128),dtype='f4')
        for case in (dense,tiled,lambda *x:tiled(*x,kv_outer=True)):
            k[-1]=0
            before=case(q,k,v)
            k[-1]=1e3
            y=case(q,k,v)
            np.testing.assert_array_equal(y[:,:-1],before[:,:-1])
            np.testing.assert_allclose(y[0,:-1,0],np.arange(192)/2,rtol=1e-6)
            self.assertEqual(y[1,-1,127],192)

    def test_cutoff(self):
        rows=[dict(tokens=i,code=1,cached=c,linked=l)
              for i,c,l in [(1,3,1),(2,1,2),(4,8,1),(5,2,11)]]
        self.assertEqual(cutoff(rows,'code'),4)
        self.assertEqual(cutoff([rows[-1]],'code'),0)


class EvidenceTests(unittest.TestCase):
    def test_historical(self):
        rows=historical()
        self.assertEqual({(int(r['T']),int(r['P'])) for r in rows},
                         {(n,p) for n in (512,1024,2048,4096,8192) for p in (1,2,4,8,16)})

    def test_weighted_ratios(self):
        for name in ('register','sram'):
            data,extra=evaluate(name)
            for r in extra:
                if r['trace']!='pooled':
                    continue
                self.assertAlmostEqual(r['cached_over_linked'],r['cached_ms']/r['linked_ms'])
                self.assertLess(r['ratio_plus_1'],r['ratio_plus_32'])
            for r in data:
                if r['trace']=='pooled':
                    self.assertEqual(r['total_cycles'],sum(x['total_cycles'] for x in data
                        if x['trace']!='pooled' and x['lanes']==r['lanes'] and x['model']==r['model']))

    def test_activations(self):
        path=OUT.parent/'activations'
        with (path/'rtl.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),16)
        idx={(r['label'],r['tokens'],r['lanes'],r['serial']):r for r in rows}
        self.assertEqual(len(idx),16)
        for (label,n,w,serial),r in idx.items():
            self.assertEqual(int(r['failures']),0)
            self.assertEqual(r['head'],idx[label,n,w,'0']['head'])
            clocks=int(n)*{4:115,8:71}[int(w)]+128
            if int(serial)==0:
                clocks+=131+139*((int(n)-1)//32)
            self.assertEqual(clocks,int(r['cycles']))
        with (path/'cpu.csv').open() as f:
            medians=list(csv.DictReader(f))
        self.assertEqual(len(medians),24)
        for r in medians:
            self.assertLess(float(r['max_abs_vs_fp64']),5e-6)

    def test_banked_replay(self):
        with (OUT.parent/'blockwise/memory.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),18)
        self.assertEqual(sum(int(r['rows']) for r in rows),26)
        self.assertEqual(sum(int(r['rows'])*int(r['keys']) for r in rows),11216)
        for r in rows:
            self.assertEqual(int(r['word_mismatches']),0)
            self.assertEqual(int(r['excess_vs_register']),0)
            if r['stalls']=='0':
                n,w=int(r['keys']),int(r['lanes'])
                ticks=n*{4:115,8:71}[w]+131+139*((n-1)//32)+128
                self.assertEqual(int(r['observed_cycles']),ticks*int(r['rows']))


if __name__=='__main__':
    unittest.main()
