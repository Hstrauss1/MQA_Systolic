"""Independent checks of workload provenance, bytes, causal coverage and summaries."""
from collections import Counter
import math
import unittest

from real_attention import (DESIGNS, DEST, DIGEST, MODELS, NS, blocks, floors,
                            percentile, read, schedule)
from real_trace import histogram


class Workloads(unittest.TestCase):
    def test_trace(self):
        rows = histogram()
        self.assertEqual(len(rows),4119)
        for tag,count,lo,hi in [('code',8819,3,7437),('conv',19366,2,14050)]:
            lengths = [r['tokens'] for r in rows if r[tag]]
            self.assertEqual(sum(r[tag] for r in rows),count)
            self.assertEqual((min(lengths),max(lengths)),(lo,hi))
        self.assertEqual(rows,[{k:int(v) for k,v in r.items()} for r in read(DEST/'lengths.csv')])

    def test_causal_coverage_and_stable_softmax(self):
        for c in (3,5,7):
            for n in (1,c,c+1,c*2-1,c*3+2):
                touched = Counter()
                for lo,hi in blocks(n,c):
                    self.assertTrue(1<=hi-lo<=c)
                    for q in range(lo,hi):
                        m,den,out = -math.inf,0.,0.
                        scores = []
                        for j in range(hi):
                            if j>q:
                                continue
                            touched[q,j]+=1
                            x = math.cos((q+1)*(j+3))*8
                            scores.append(x)
                            new_m = max(m,x)
                            a,b = math.exp(m-new_m),math.exp(x-new_m)
                            den,out = a*den+b,a*out+b*j
                            m = new_m
                        weights = [math.exp(x-max(scores)) for x in scores]
                        expected = sum(j*y for j,y in enumerate(weights))/sum(weights)
                        self.assertAlmostEqual(out/den,expected,places=11)
                self.assertEqual(touched,Counter((q,j) for q in range(n) for j in range(q+1)))

    def test_dataflow(self):
        for w,(cols,ii) in DESIGNS.items():
            c = cols-1
            for n in (1,c-1,c,c+1,512,2048,14050):
                count = (n+c-1)//c
                steps = sum(range(n,0,-c))
                for model in MODELS[:4]:
                    r = schedule(n,w,512,model)
                    keys = count*n if model=='dense' else steps
                    pairs = n*n if model=='dense' else sum(min(c,j)*j for j in range(n,0,-c))
                    self.assertGreaterEqual(pairs,n*(n+1)//2)
                    self.assertEqual(r['key_steps'],keys)
                    score_bytes = 512*pairs if model in ('dense','triangular') else 0
                    expected = 16384*n+512*(n if model=='cached' else keys)+score_bytes
                    self.assertEqual(r['bytes'],expected)
                    self.assertLessEqual(r['peak'],8388608)
                    self.assertGreaterEqual(r['cycles']*512,r['bytes'])
                    self.assertGreaterEqual(r['cycles']*256,r['local_bytes'])
                    if model=='cached':
                        self.assertGreaterEqual(r['cycles'],steps*ii+128//w*count)
                        self.assertEqual(r['bytes'],floors(n,w,512)['tiled_floor']['bytes'])

    def test_quantiles(self):
        self.assertEqual(percentile([(5,2),(1,2),(2,1)],.5),2)
        self.assertEqual(percentile([(5,2),(1,2),(2,1)],1),5)

    def test_saved_summaries(self):
        self.validate_summaries('',{4:187,8:141})

    @unittest.skipUnless((DEST/'sram_summary_512_0.csv').is_file(),'optional SRAM trace')
    def test_sram_summaries(self):
        self.validate_summaries('sram_',{4:327,8:197})

    def validate_summaries(self,prefix,geometry):
        data = read(DEST/(prefix+'per_length_512_0.csv'))
        self.assertEqual(len(data),8238)
        summaries = read(DEST/(prefix+'summary_512_0.csv'))
        self.assertEqual(len(summaries),112)
        for r in data:
            n,w = int(r['tokens']),int(r['lanes'])
            c = geometry[w]
            self.assertEqual(c,int(r['cols']))
            packets = sum(range(n,0,-c))
            spills = sum(max(0,k-504) for k in range(n-c,0,-c))
            expected = 512*n+8192*(packets+n)+33280*spills
            self.assertEqual(int(r['linked_bytes']),expected)
            self.assertEqual(int(r['cached_bytes']),16896*n)
            self.assertLessEqual(int(r['cached_peak']),8388608)
            self.assertEqual(int(r['cached_key_steps']),sum(range(n,0,1-c)))
        for tag in DIGEST:
            for w in DESIGNS:
                subset = [r for r in data if int(r['lanes'])==w]
                self.assertEqual(len(set(r['tokens'] for r in subset)),4119)
                totals = [r for r in summaries if r['trace']==tag and int(r['lanes'])==w]
                for ref in (r for r in totals if r['bucket']=='all'):
                    m = ref['model']
                    values = sorted(int(r[m+'_cycles']) for r in subset for _ in range(int(r[tag])))
                    self.assertEqual(len(values),int(ref['requests']))
                    self.assertEqual(sum(values),int(ref['total_cycles']))
                    self.assertEqual(sum(int(r['total_cycles']) for r in totals if
                                         r['bucket']!='all' and r['model']==m),sum(values))
                    self.assertAlmostEqual(float(ref['mean_ms']),sum(values)*NS/1e6/len(values))
                    for p in (50,95,99):
                        self.assertEqual(float(ref[f'p{p}_ms']),values[(p*len(values)-1)//100]*NS/1e6)

    def test_policy_replays(self):
        self.validate_policy_table('quantiles.csv',{4:187,8:141})

    @unittest.skipUnless((DEST/'quantiles_sram.csv').is_file(),'optional mapped SRAM run')
    def test_sram_quantiles(self):
        self.validate_policy_table('quantiles_sram.csv',{4:327,8:197})

    @unittest.skipUnless((DEST.parent/'sram/w4_trace.txt').is_file(),'optional 1RW traces')
    def test_sram_banks(self):
        from real_banks import audit
        for w in DESIGNS:
            result = audit(w)
            self.assertEqual(result['minimum_read_write_gap'],5)
            self.assertEqual(result['egress_cycles'],33)

    def validate_policy_table(self,filename,geometry):
        cases = read(DEST/filename)
        self.assertEqual(len(cases),72)
        self.assertEqual(len({(r['trace'],r['percentile'],r['bw'],r['lanes']) for r in cases}),72)
        for r in cases:
            self.assertEqual(int(r['cols']),geometry[int(r['lanes'])])
            self.assertLessEqual(float(r['area_mm2']),580.)
            self.assertEqual(int(r['cached_bytes']),16896*int(r['tokens']))
            self.assertEqual(int(r['linked']),min(int(r[p]) for p in ('spill','group','hybrid')))
            self.assertEqual(r[r['winner']],r['linked'])
            self.assertLessEqual(int(r['tiled_floor']),min(int(r['cached']),int(r['linked'])))


if __name__=='__main__':
    unittest.main()
