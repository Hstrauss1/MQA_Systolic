"""Audit the wavefront CSVs with Python stdlib only.

Replay handshakes and account for every clock. Digests and FP64 error
maxima are captured summaries. Recomputing the tensors requires the
separate RTL drivers and original fixtures.
"""
import csv
import itertools
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]/'results/stationary'
CASES = ('baseline','reuse','random','late','tie')
SHAPES = ((1,4),(2,4),(4,4),(8,8),(16,16))
SEED = 0x12608a3b


def load(name):
    with (ROOT/(name+'.csv')).open(newline='',encoding='ascii') as f:
        return [{k:(v if k=='source' or k.endswith('sha256') else
                    float(v) if k.startswith('max_abs') else int(v))
                 for k,v in r.items()} for r in csv.DictReader(f)]


class Clock:
    """Deterministic xorshift32 used by both benches, advanced once per clock."""
    def __init__(self):
        self.t = 0
        self.rng = SEED

    def tick(self):
        x = self.rng
        x ^= (x<<13)&0xffffffff
        x ^= x>>17
        x ^= (x<<5)&0xffffffff
        self.t += 1
        self.rng = x
        return x

    def advance(self,count):
        for _ in range(count):
            self.tick()

    def feed(self,count,bit,stall,held=False):
        start = self.t
        for i in range(count):
            while not ((self.tick()>>bit)&3 or not stall or (held and i==0)):
                pass
        return self.t-start-count

    def emit(self,rows,stall):
        start = self.t
        for _ in range(rows):
            for beat in range(33):
                if stall and beat in (0,32):
                    self.tick()  # first offer of header and last beat always blocked
                while ((self.tick()>>6)&7) < 3 and stall:
                    pass
        return self.t-start-33*rows


def wave_times(n,h,l,w,barrier,stream,stall):
    step = 128//l
    drain = 131+(h-1)+21+128//w
    clock = Clock()
    waits = clock.feed(32*n,1,stall)
    arrivals = []
    for i in range(n):
        wait = clock.feed(32,3,stall)
        if not stream or i==0:
            waits += wait
        arrivals.append(clock.t)
    first = arrivals[0] if stream else arrivals[-1]
    # A missing query cannot use a partial slot. Round each release up
    # to the next slot, accounting for earlier queued arrivals.
    slot = -1
    for release in arrivals:
        slot = max(slot+1,(release-first+step-1)//step)
    missed = slot+1-n
    start = first+missed*step
    visits = 0
    previous = {}
    t = start
    for base in range(0,n,2):
        if base and barrier:
            t += drain-step
        for q in range(base,n):
            # Each repeated Q must have completed its previous 128 reads.
            # Empty slots only affect the first pass. Hardware uses the
            # same conservative turn guard even after a delayed launch.
            t = max(t,previous.get(q,-128)+128)
            previous[q] = t
            visits += 1
            t += step
    compute = t-step+drain-start
    bubbles = compute-(visits-1)*step-drain
    clock.advance(start+compute-clock.t)
    waits += clock.emit(n,stall)
    return dict(cycles=clock.t,interval=step,visits=visits,compute=compute,
                turn_bubbles=bubbles,empty_slots=missed,waits=waits,
                io=65*n+32*(1 if stream else n))


def control_times(clock,n,stall):
    start = clock.t
    kw = clock.feed(32*n,1,stall)
    qw = ow = steps = 0
    for end in range(2,n+1,2):
        # cached_array holds the first offered Q beat during KV load or
        # the previous tile. Its stimulus RNG persists across commands.
        qw += clock.feed(64,3,stall,held=True)
        clock.advance(1+115*end)
        steps += end
        ow += clock.emit(2,stall)
    return dict(cycles=clock.t-start,kv_wait=kw,q_wait=qw,out_wait=ow,
                kv_cycles=32*n,q_cycles=32*n,output_cycles=33*n,
                prime_cycles=n//2,key_steps=steps,compute_cycles=115*steps)


def expected_wave(stream):
    for n,h in itertools.product((8,16),(1,2)):
        shapes = [(l,w,0) for l,w in SHAPES]
        if not stream and h==2:
            shapes += [(4,8,0),(4,16,0),(8,16,0),(4,4,1),(16,16,1)]
        for l,w,b in shapes:
            yield 'baseline',n,h,l,w,b,stream,0
            yield 'reuse',n,h,l,w,b,stream,0
            if not b:
                yield 'baseline',n,h,l,w,b,stream,1
                if h==2 and l==w and l in (4,16):
                    for case in CASES[2:]:
                        yield case,n,h,l,w,b,stream,0


class TestWaveEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctrl = load('wave_control')
        cls.long_ctrl = load('wave_control_long')
        cls.wave = load('wave_array')
        cls.stream = load('wave_qstream')
        cls.long_wave = load('wave_long')

    def test_coverage(self):
        fields = ('source','tokens','heads','contexts','lanes','barrier','stream','stalls')
        def ids(rows,columns):
            return [tuple(r[k] for k in columns) for r in rows]
        for rows,stream in ((self.wave,0),(self.stream,1)):
            self.assertCountEqual(ids(rows,fields),list(expected_wave(stream)))
        self.assertCountEqual(ids(self.long_wave,fields),
                              [('baseline',32,2,l,l,0,1,0) for l in (4,8,16)])
        cols = ('source','tokens','heads','stalls')
        self.assertCountEqual(ids(self.ctrl,cols),itertools.product(CASES,(8,16),(1,2),(0,1)))
        self.assertEqual(ids(self.long_ctrl,cols),[('baseline',32,2,0)])

    def check_fields(self,row,expected):
        for k,v in expected.items():
            self.assertEqual(row[k],v,k)

    def test_cached_clocks(self):
        ctrl = {(r['tokens'],r['heads'],r['source'],r['stalls']):r
                for r in self.ctrl+self.long_ctrl}
        for n,h in [(8,1),(8,2),(16,1),(16,2),(32,2)]:
            clock = Clock()
            jobs = [('baseline',0)] if n==32 else itertools.product(CASES,(0,1))
            for source,stall in jobs:
                r = ctrl[n,h,source,stall]
                with self.subTest(n=n,h=h,source=source,stall=stall):
                    self.check_fields(r,control_times(clock,n,stall))
                    self.check_fields(r,dict(columns=2,lanes=4,pairs_per_beat=4,
                        active_head_keys=h*n*(n+1)//2,software_fp32_words=130*n*h))

    def test_wave_clocks_and_memory(self):
        for r in self.wave+self.stream+self.long_wave:
            with self.subTest(row=r):
                n,h = r['tokens'],r['heads']
                plan = wave_times(n,h,r['contexts'],r['lanes'],r['barrier'],r['stream'],r['stalls'])
                self.check_fields(r,plan)
                self.assertEqual(r['cycles'],r['compute']+r['io']+r['waits']+
                                 r['empty_slots']*r['interval'])
                visits = sum(q//2+1 for q in range(n))
                valid = sum(range(1,n+1))
                restores = sum(q//2 for q in range(n))
                self.check_fields(r,dict(visits=visits,lower_scores=2*h*visits,
                    valid_updates=h*valid,k_reads=32*n,q_reads=32*h*visits,
                    v_reads=32*valid,u_reads=64*h*(restores+n),u_writes=64*h*visits))

    def test_striped_k_equivalence(self):
        def key(r):
            return tuple(r[k] for k in ('tokens','heads','source','stalls','stream','barrier'))
        pairs={key(r):r for r in self.wave+self.stream+self.long_wave
               if r['contexts']==r['lanes']==4}
        rows=load('wave_stripe4')
        self.assertEqual(len(rows),41)
        self.assertCountEqual([key(r) for r in rows],pairs.keys())
        for row in rows:
            expected=dict(pairs[key(row)],k_reads=64*row['visits'])
            self.assertEqual(row,expected)

    def test_energy_and_accesses(self):
        for name in ('score4','stripe4'):
            with (ROOT/(name+'_comparison.csv')).open() as f:
                cases=list(csv.DictReader(f))
            self.assertEqual(len(cases),4)
            with (ROOT/(name+'_power.csv')).open() as f:
                data=[r for r in csv.DictReader(f)
                      if float(r['slew_ps'])==30 and not float(r['incremental_wire_ff'])]
            self.assertEqual(len(data),2)
            for r in data:
                self.assertEqual(int(r['writes']),2048)
                self.assertEqual(int(r['reads']),4352 if name=='stripe4' else 3328)
                self.assertEqual(int(r['clock_pulses']),int(r['reads'])+int(r['writes']))
            for r in cases:
                if r['mode']!='gated':
                    continue
                p=max(float(d['total_w']) for d in data)*1000
                ref=float(r['reference_mw'])
                ratio=int(r['reference_clocks'])/1408
                leakage=float(data[0]['leakage_w'])*1000
                self.assertAlmostEqual(p,float(r['candidate_mw']))
                self.assertAlmostEqual(p*1408*.006,float(r['candidate_nj']))
                self.assertAlmostEqual(p/(ref*ratio),float(r['energy_ratio']))
                self.assertAlmostEqual(ratio*(ref-leakage)/(p-leakage),float(r['cap_rate']))

    def test_tile_budgets(self):
        from stripe_budget import sweep
        with (ROOT/'stripe_budget.csv').open() as f:
            saved=list(csv.DictReader(f))
        rows=list(sweep())
        self.assertEqual(len(rows),252)
        self.assertEqual(len(rows),len(saved))
        for r,old in zip(rows,saved):
            for k,v in r.items():
                if isinstance(v,str):
                    self.assertEqual(v,old[k])
                else:
                    self.assertAlmostEqual(v,float(old[k]))
            self.assertLessEqual(r['cached_area_um2'],r['area_limit_um2'])
            self.assertLessEqual(r['striped_area_um2'],r['area_limit_um2'])
            self.assertLessEqual(r['rate_vs_best'],r['relative_rate'])
            if r['setting']=='pair' and r['cached_copies']==2:
                self.assertEqual(r['best_control'],'two_cached')
                self.assertAlmostEqual(r['relative_energy']*r['relative_rate'],1.)
            if r['setting']=='single':
                self.assertEqual(r['best_control'],'cached')

    def test_fingerprints_and_recorded_errors(self):
        references = {}
        for r in self.ctrl+self.long_ctrl:
            key = (r['source'],r['tokens'],r['heads'])
            for name in ('output_sha256','serial_software_sha256'):
                self.assertRegex(r[name],r'^[0-9a-f]{64}$')
            record = tuple(r[k] for k in ('serial_software_sha256','output_sha256',
                                          'max_abs_error','max_abs_raw','max_abs_vs_serial'))
            self.assertEqual(references.setdefault(key,record),record,key)
            self.assertTrue(0 <= r['max_abs_raw'] <= 3e-5,key)
            self.assertTrue(0 <= r['max_abs_error'] <= 5e-6,key)
            self.assertTrue(0 <= r['max_abs_vs_serial'] <= 5e-6,key)
        errors = {}
        for r in self.wave+self.stream+self.long_wave:
            key = (r['source'],r['tokens'],r['heads'])
            self.assertEqual(r['output_sha256'],references[key][0],key)
            self.assertTrue(0 <= r['max_abs_error'] <= 5e-6,key)
            self.assertEqual(errors.setdefault(key,r['max_abs_error']),r['max_abs_error'],key)
            # The three recorded infinity-norm distances use the same FP64
            # reference, so they must also obey the triangle inequality.
            a,b,d = r['max_abs_error'],references[key][2],references[key][4]
            self.assertTrue(abs(a-b)-1e-15 <= d <= a+b+1e-15,key)
        self.assertEqual(references.keys()-errors.keys(),
                         set(itertools.product(CASES[2:],(8,16),(1,))))


if __name__=='__main__':
    unittest.main(verbosity=2)
