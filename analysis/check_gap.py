"""Independent structural checks for the schedule projections."""
from itertools import product
import unittest

from gap_area import geom
from gap_dual import dual,last_window
from gap_wave import (OUT,II,D,KV,SRAM,LOCAL,TRACE,window,staged,starts,
                      exchange,direct,ring,read)


def replay_pair(lo,width,c,k=0):
    """Simulate a one-key delay at each relay. No timing formula for K."""
    assert 0<width<=c and (k==0 or width==c)
    mid=lo+width
    hi=mid+c
    sequence={q:[] for q in range(lo,hi)}
    state=[None]*(c-1)
    end={}
    for t in range(lo+hi+2+k):
        incoming=t-lo-2
        keys=[incoming if 0<=incoming<hi else None]+state
        # A relay may forward through a position whose query already ended.
        state=keys[:-1]
        for j in range(c):
            if j<width and t<=lo+j:
                q=lo+j
                sequence[q].append(t)
                end[q]=t+1
            elif keys[j] is not None:
                assert t>=lo+2+j
                q=hi-1-exchange(j,c,k)
                if keys[j]<=q:
                    sequence[q].append(keys[j])
                    end[q]=t+1
    for q,keys in sequence.items():
        assert keys==list(range(q+1))
    for j in range(c):
        q=hi-1-exchange(j,c,k)
        assert end[q]==lo+2+hi+j-exchange(j,c,k)
    return sequence


class Checks(unittest.TestCase):
    @unittest.skipUnless((OUT.parent/'cached/paired.csv').exists(),'generate paired RTL runs')
    def test_rtl_slots(self):
        checked=set()
        for r in read(OUT.parent/'cached/paired.csv'):
            if int(r['stalls']):
                continue
            w,c,n=(int(r[k]) for k in ('lanes','positions','tokens'))
            h=int(r['heads'])
            if n!=2*c:
                continue
            pair=r['relay']!='rolling'
            predicted=direct(w,n,c,pair,pair)
            self.assertEqual(predicted['slots'],int(r['key_steps']))
            self.assertEqual(predicted['slots']*II[w],int(r['compute_cycles']))
            self.assertEqual(int(r['active_head_keys']),h*n*(n+1)//2)
            self.assertEqual(int(r['turnover_extension']),0)
            checked.add((c,w))
        self.assertTrue({(3,4),(3,8),(4,4),(4,8)}<=checked)

    def test_neighbor_hops(self):
        for c in range(2,13):
            for lo in (0,1,c-1,2*c):
                for width in range(1,c+1):
                    replay_pair(lo,width,c)
        for c in (40,41,197,326,332):
            replay_pair(3,c,c,20)

    def test_causal_boundaries(self):
        for c in (3,7,20,197,326,332):
            for n in (1,c-1,c,c+1,2*c-1,2*c,2*c+1,5*c+9):
                groups=starts(n,c)
                self.assertEqual([j for a,b in groups for j in range(a,b)],list(range(n)))
                self.assertEqual(sum(b for a,b in groups),sum(range(n,0,-c)))
                for w in II:
                    r=direct(w,n,c,True,True)
                    useful=n*(n+1)//2
                    self.assertGreaterEqual(r['slots']*c,useful)
                    self.assertEqual(r['bytes'],n*16896)
                    self.assertEqual(r['pairs'],len(groups)//2)
                    self.assertGreaterEqual(r['overhead'],0)
                    if r['staged']:
                        self.assertLessEqual(n*KV+c*8192,SRAM)

    def test_ring_key_residence(self):
        for c,n in product((3,4,7),range(1,53)):
            occupied={}
            last=0
            for q in range(n):
                g,j=divmod(q,c)
                begin=c*g*(g+1)//2+j
                for key in range(c*(g+1)):
                    slot,col=begin+key,key%c
                    self.assertNotIn((slot,col),occupied)
                    occupied[slot,col]=key
                    last=max(last,slot+1)
            self.assertEqual(ring(4,n,c)['slots'],last)
            for col in range(c):
                # A change may affect only one column in a given slot.
                for slot in range(1,last):
                    before,after=occupied.get((slot-1,col)),occupied.get((slot,col))
                    if before is not None and after is not None and before!=after:
                        self.assertEqual(slot%c,col)

    def test_io(self):
        for w in II:
            # Two independent source reads still fit within a key step.
            self.assertLessEqual(2*(D//w),II[w])
            self.assertLessEqual(4*w,LOCAL)
            for q,o in product(range(8),repeat=2):
                for size in (1,4,15,24,43):
                    self.assertGreaterEqual(window(w,size,q,o,II[w]),size*II[w])
                    self.assertGreaterEqual(last_window(w,size,q,o),size*II[w])
                self.assertGreater(staged(w,64,q,o),64*32)

    def test_dual_overlap(self):
        for w in II:
            for b in (4,7,99,166):
                for n in (1,b,b+1,2*b,7*b+1,10*b-1,14050 if b>90 else 53):
                    events=[]
                    clocks,lower=dual(n,w,b,events)
                    self.assertGreaterEqual(clocks,lower)
                    self.assertEqual(sorted((lo,hi) for _,_,_,lo,hi in events),starts(n,b))
                    for prev,this in zip(events,events[1:]):
                        self.assertTrue(prev[1]<=this[0] or prev[2]==this[2]==2)

    def test_area_and_summaries(self):
        hist={int(r['tokens']):r for r in read(TRACE/'lengths.csv')}
        self.assertEqual(len(hist),4119)
        # Only these experiments have six paired-wave summaries. The
        # independent banked storage sweep has its own geometry audit.
        for f in (OUT/'proxy_area.csv', OUT/'mapped_area.csv'):
            refs=read(f)
            raw=read(OUT/(f.name.replace('_area.csv','_lengths.csv')))
            self.assertEqual((len(refs),len(raw)),(6,8238))
            for r in refs:
                w=int(r['lanes'])
                geo=geom(w,float(r['pe_um2']),float(r['link_um2']),float(r['control_um2']))
                for k in geo:
                    self.assertEqual(geo[k][0],int(r[k+'_cols']))
                    self.assertLessEqual(float(r[k+'_area']),580.)
                tag=r['trace']
                data=[s for s in raw if int(s['lanes'])==w]
                for s in data:
                    self.assertEqual(s['conv'],hist[int(s['tokens'])]['conv'])
                    self.assertEqual(s['code'],hist[int(s['tokens'])]['code'])
                    self.assertEqual(int(s['pooled']),int(s['code'])+int(s['conv']))
                    self.assertGreaterEqual(int(s['dual']),int(s['dual_floor']))
                count=sum(int(s[tag]) for s in data)
                self.assertEqual(count,int(r['requests']))
                for k in ('cache','dual','paired','skew'):
                    cycles=sum(int(s[k])*int(s[tag]) for s in data)
                    self.assertAlmostEqual(cycles/(count*200000),float(r[k+'_ms']))


if __name__=='__main__':
    unittest.main()
