"""Verify closed-form projections by launching queries individually."""
import unittest
from itertools import product
from experiment_width import read
from wave_scale import OUT, SHAPES, CAPS, schedule, cached, histogram


def enumerate_events(n,cap,l,w,barrier,h=2):
    end = n+n%2
    # Build full chunks from the end, retaining a short initial chunk.
    groups = []
    while end:
        start = max(0,end-(cap or end))
        groups.insert(0,(start,end))
        end = start
    s = 128//l
    beats = 128//w
    t = kv = visits = pages = primes = saved = 0
    prior = {}
    lane_free = [0]*l
    for lo,hi in groups:
        t += (hi-lo)*32  # Q
        launch = 32
        for j in range(1,hi-lo):
            launch = max(launch+s,(j+1)*32)
        saved += (hi-lo)*32 + (hi-lo-1)*s - launch
        last_key = {i:-1 for i in range(lo,hi)}
        for left,right in groups:
            if left>=hi:
                break
            kv += right-left
            pages += 1
            primes += (hi-lo)//2
            t += (right-left)*32
            last = None
            cold = None
            for k in range(left,right,2):
                for i in range(max(k,lo),hi):
                    if i in prior:
                        t = max(t,prior[i]+128)  # previous serial Q port release
                        assert prior[i]+131+18 < t+131
                        assert prior[i]+131+21 < t+131+8  # same-beat RAW
                    if i==max(k,lo):
                        assert cold is None or cold+128<=t
                        cold = t
                    else:
                        assert t==last+s  # no gaps inside a K delay-line run
                    # Context reuse, V issue spacing, and beat parity for carry.
                    slot = visits%l
                    assert lane_free[slot]<=t
                    lane_free[slot] = t+128
                    if last is not None:
                        assert t-last>=beats
                        if t-last<beats+13:
                            assert (t+139-last-152)%2==1
                    assert last_key[i]+1==k
                    last_key[i]=min(i,k+1)
                    prior[i]=last=t
                    visits += 1
                    t += s
                last_commit = last+131+h-1+21+(beats-1)
                if barrier:
                    t = last_commit+1
            t = last_commit+1
        assert all(i==j for i,j in last_key.items())
        t += (hi-lo)*33  # external output
    return t,kv,visits,pages,primes,t-saved


class TestWaveScale(unittest.TestCase):
    def test_calendar(self):
        for n in (*range(1,40),63,64,65,93,128,135,257):
            for cap,(l,w),barrier in product(CAPS,SHAPES,(False,True)):
                plan = schedule(n,cap,l,w,barrier)
                t,kv,v,p,primes,stream = enumerate_events(n,cap,l,w,barrier)
                self.assertEqual((t,kv,v,p),(plan['cycles'],plan['kv_rows'],
                                 plan['visits'],plan['pages']),(n,cap,l,w,barrier))
                self.assertEqual(plan['cached_same_pages'],plan['io']+115*v+primes)
                self.assertEqual(plan['qstream_cycles'],stream)
            self.assertEqual(cached(n),97*n+sum(115*j+1 for j in range(n,0,-2)))

    def test_control(self):
        rows = read(OUT/'wave_control.csv')
        self.assertEqual(len(rows),40)
        for r in rows:
            wait = sum(int(r[k]) for k in ('kv_wait','q_wait','out_wait'))
            self.assertEqual(cached(int(r['tokens']))+wait,int(r['cycles']))

    def test_array(self):
        # Independently captured using native Icarus on H=2, random, no waits.
        for n,l,w,b,expected in ((8,16,16,0,1377),(16,16,16,0,2729),
                                 (8,4,4,1,2028),(16,4,4,0,4073)):
            self.assertEqual(schedule(n,0,l,w,b)['cycles'],expected)
        files = list(OUT.glob('wave_array*.csv'))+list(OUT.glob('wave_qstream*.csv'))
        for path in files:
            for r in read(path):
                n,h,l,w,b = (int(r[k]) for k in ('tokens','heads','contexts','lanes','barrier'))
                plan = schedule(n,0,l,w,b,h)
                stream = int(r.get('stream',0))
                io = plan['io']-stream*32*(n-1)
                self.assertEqual(int(r['io']),io)
                missed = int(r.get('empty_slots',0))*(128//l)
                self.assertEqual(plan['compute']+io+missed+int(r['waits']),int(r['cycles']))
                if not int(r['stalls']):
                    self.assertEqual(plan['qstream_cycles' if stream else 'cycles'],int(r['cycles']))
                for k in ('compute','visits','turn_bubbles'):
                    self.assertEqual(plan[k],int(r[k]))

    def test_weighting(self):
        frequencies = histogram()
        rows = read(OUT/'scale_lengths.csv')
        summary = read(OUT/'scale.csv')
        self.assertEqual(len(summary),3*len(CAPS)*len(SHAPES)*2)
        self.assertEqual(len(rows),len(CAPS)*len(frequencies))
        self.assertEqual(sum(r['code']+r['conv'] for r in frequencies),28185)
        for cap in CAPS:
            samples = [r for r in rows if int(r['cap'])==cap]
            self.assertEqual([int(r['tokens']) for r in samples],[r['tokens'] for r in frequencies])
            for r in summary:
                if int(r['cap'])!=cap:
                    continue
                key = ('barrier' if int(r['barrier']) else 'overlap')+f'_l{r["contexts"]}_w{r["lanes"]}'
                trace = r['trace']
                weights = [a[trace] if trace!='pooled' else a['conv']+a['code'] for a in frequencies]
                self.assertEqual(sum(weights),int(r['requests']))
                self.assertEqual(int(r['qstream_cycles']),int(r['cycles'])-
                    (int(r['padded'])-int(r['groups']))*min(32,128//int(r['contexts'])))
                for k in ('cycles','cached','kv_rows','payload_bytes'):
                    field = key if k=='cycles' else k
                    self.assertEqual(sum(int(a[field])*w for a,w in zip(samples,weights)),int(r[k]))


if __name__=='__main__':
    unittest.main(verbosity=2)
