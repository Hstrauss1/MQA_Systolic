"""Independent event schedules and CSV audits for stripe_trace.py (stdlib)."""
from collections import Counter
import csv
import gzip
import unittest
import stripe_trace as st


def tiled_events(n,p,rolling):
    # Prime a key at t. Allow reuse of that token bank 115 clocks later.
    initial = min(n,8)
    t = initial*p.kv
    fills = initial
    start = 0
    seen_long = False
    ops = 0
    for end in range(n%2 or 2,n+1,2):
        writes_done = 0
        prime = []
        for key in range(end):
            earliest = prime[-1]+115 if key else 0
            if key>=(6 if seen_long else 8):
                bank_free = prime[key-2]+115 if key>=8 else 0
                writes_done = max(writes_done,bank_free)+p.kv
                earliest = max(earliest,writes_done)
                fills += 1
            prime.append(earliest)
        seen_long |= end>8
        for q in range(start,end):
            ops += q+1
        # In rolling mode the boundary Q load primes K0. The first
        # retirement of each two-row tile can run inside the final key.
        t += prime[-1]+115+(not rolling or start==0)
        t += (end-start)*(p.q+p.out)
        if rolling and end-start==2:
            retire = p.out+(p.q if end<n else 0)
            t -= min(retire,114)
        start = end
    return t,fills,ops


def direct_events(n,p,fixed):
    stop = ((n+7)//8)*8 if fixed else n+n%2
    groups = []
    while stop:
        start = max(0,stop-8)
        groups.insert(0,(start,stop))
        stop = start
    t = fills = visits = ops = 0
    for lo,hi in groups:
        last = {q:-1 for q in range(lo,hi)}
        for a,b in groups:
            if a>=hi:
                break
            fills += b-a
            t += (b-a)*p.kv
            begin = t
            busy = {}
            paired_reads = set()
            if a==0:
                t += p.q
            for key in range(a,b,2):
                for q in range(max(key,lo),hi):
                    if key==0:
                        ready = begin+(q-lo+1)*p.q
                        while t<ready:
                            t += 32
                    assert last[q]==key-1
                    assert busy.get(q,0)<=t
                    busy[q]=t+128
                    last[q]=min(q,key+1)
                    for offset in range(0,128,4):
                        # A bank pair holds even and odd K. No two
                        # contexts may address a pair on the same tick.
                        access = t+offset,offset//32
                        assert access not in paired_reads
                        paired_reads.add(access)
                    ops += 1+(q>key)
                    visits += 1
                    t += 32
                if key+2<b:
                    # The hardware guards the next suffix even if earlier
                    # Q stalls made the actual previous accesses sparse.
                    next_q = max(lo,key+2)
                    t += max(0,128-32*(hi-next_q))
            t += 184-32
        assert all(q==k for q,k in last.items())
        t += (hi-lo)*p.out
    return t,fills,visits,ops


class TestStripeTrace(unittest.TestCase):
    def test_event_schedules(self):
        for p in (st.Port(32,32,33),st.Port(64,32,65),st.Port(114,57,116),
                  st.Port(115,58,117),st.Port(116,58,118),st.Port(173,87,176),
                  st.Port(402,201,409),st.Port(403,202,410),st.Port(1024,512,1040)):
            for n in (*range(1,36),64,79):
                for mode in (False,True):
                    events,fills,visits,ops = direct_events(n,p,mode)
                    a = st.stripe(n,p,fixed=mode)
                    self.assertEqual((a.cycles,a.kv_rows),(events,fills),(n,p,mode))
                    self.assertEqual(a.ram_reads,(64+32+64)*visits+32*ops)
                    events,fills,ops = tiled_events(n,p,mode)
                    c = st.tiled(n,p,mode)
                    self.assertEqual((c.cycles,c.kv_rows),(events,fills),(n,p,mode))
                    self.assertEqual(c.ram_writes,64*fills+32*n+64*ops)

    def test_striped_key_layout(self):
        layout = {}
        for token in range(8):
            for word in range(32):
                bank = 2*(word//8)+token%2
                address = 8*(token//2)+word%8
                self.assertNotIn((bank,address),layout)
                layout[bank,address] = token,word
        for base in (0,2,4,6):
            for dim in range(0,128,4):
                for lane in (0,1):
                    bank = 2*((dim>>5)&3)+lane
                    address = ((base&6)<<2)|((dim>>2)&7)
                    self.assertEqual(layout[bank,address],(base+lane,dim//4))

    def test_calibration(self):
        money = st.power()
        ctrl = {r['source']:r for r in st.read(st.OUT/'wave_control.csv')
                if (r['tokens'],r['heads'],r['stalls'])==('8','1','0')}
        for point in money.values():
            for d,r in point.items():
                b = st.bill_for(8,d,st.Port(32,32,33))
                self.assertEqual((b.cycles,b.ram_reads,b.ram_writes),
                                 tuple(int(r[k]) for k in ('cycles','reads','writes')))
                digest = 'output_sha256' if d in st.TILED else 'serial_software_sha256'
                self.assertEqual(r['sha256'],ctrl[r['source']][digest])
        relay = [r for name in ('wave_array','wave_qstream','wave_long')
                 for r in st.read(st.OUT/(name+'.csv'))]
        def signature(r):
            return tuple(sorted((k,v) for k,v in r.items() if k!='k_reads'))
        found = {signature(r):r for r in relay}
        rows = st.read(st.OUT/'wave_stripe4.csv')
        self.assertEqual(len(rows),41)
        if 'lean4' in st.DESIGNS:
            self.assertCountEqual(st.read(st.OUT/'wave_lean4.csv'),rows)
        for r in rows:
            other = found[signature(r)]
            self.assertEqual(int(r['k_reads']),64*int(r['visits']))
            self.assertEqual(int(other['k_reads']),32*int(r['tokens']))

    def test_absolute_service(self):
        for budget in (0,15):
            for d,(_,copies) in st.DESIGNS.items():
                frac,mw,area = st.operating(st.power()[st.MAIN],d,budget)
                self.assertLessEqual(area,278923.573)
                if budget:
                    self.assertLessEqual(mw,budget+1e-9)
                for bus in st.BUS:
                    p = st.port(bus,frac,copies)
                    for clocks,size in zip(p,(512,256,520)):
                        self.assertGreaterEqual(clocks*bus/frac+1e-8,copies*size)

    def test_shared_lower_bound(self):
        for n in range(1,120):
            prefixes = list(range(n,0,-4))
            expected = min(8,n)+sum(max(0,r-8) for r in prefixes)
            for bus in (1,3.25,16):
                cycles,kv = st.shared_bound(n,bus,1.)
                self.assertEqual(kv,expected)
                self.assertGreaterEqual(cycles,sum(prefixes)*115)
                self.assertGreaterEqual(cycles*bus,512*kv+776*n)
        base = {(r['design'],r['cap_mw'],r['b_per_6ns']):r for r in st.read(st.OUT/'stripe_trace.csv')
                if r['trace']=='pooled' and (r['source'],int(r['slew_ps']),int(r['load_ff']))==st.MAIN}
        for r in st.read(st.OUT/'stripe_trace_sensitivity.csv'):
            key = r['design'],r['cap_mw'],r['b_per_6ns']
            if float(r['dynamic_factor'])==1:
                self.assertEqual(r['cycles'],base[key]['cycles'])
                self.assertEqual(r['rate_vs_best'],base[key]['rate_vs_best'])
            cycles = int(r['four_bound_cycles'])
            elapsed = cycles/float(r['four_freq_mhz'])/1000
            self.assertAlmostEqual(elapsed/float(r['ms']),float(r['rate_vs_four_bound']))
            if not int(r['cap_mw']):
                self.assertEqual(cycles,int(r['shared_bound_cycles']))

    def test_source_provenance(self):
        jobs = st.requests()
        self.assertEqual(Counter(t for t,_,n in jobs),{'code':8819,'conv':19366})
        self.assertEqual(sum(n for t,_,n in jobs if t=='code'),18059974)
        self.assertEqual(sum(n for t,_,n in jobs if t=='conv'),22361870)
        self.assertEqual(sum(n<=8 for _,_,n in jobs),44)
        self.assertEqual(sum(n%2 for _,_,n in jobs),14208)
        lengths = {n for _,_,n in jobs}
        self.assertEqual((len(lengths),min(lengths),max(lengths)),(4119,2,14050))
        for t,sha in st.SHA.items():
            source = st.TRACE/f'{t}.csv'
            if not source.is_file():
                continue
            self.assertEqual(st.hashlib.sha256(source.read_bytes()).hexdigest(),sha)
            for r in st.read(source):
                self.assertEqual(r['TIMESTAMP'][:10],'2023-11-16')
                self.assertGreater(int(r['ContextTokens']),0)
                self.assertGreaterEqual(int(r['GeneratedTokens']),0)

    def test_archived_workload(self):
        jobs = st.requests()
        self.assertEqual(len(jobs),28185)
        self.assertEqual(sum(n for tag,i,n in jobs),40421844)
        totals = Counter()
        with gzip.open(st.OUT/'stripe_trace_requests.csv.gz','rt',newline='') as f:
            count = 0
            for r in csv.DictReader(f):
                tag,i,n = jobs[count]
                self.assertEqual((tag,i,n),(r['trace'],int(r['row']),int(r['tokens'])))
                for k,v in r.items():
                    if k in ('trace','row'):
                        continue
                    totals[tag,k] += int(v)
                    totals['pooled',k] += int(v)
                count += 1
        self.assertEqual(count,len(jobs))
        checked = 0
        for r in st.read(st.OUT/'stripe_trace.csv'):
            if (r['source'],int(r['slew_ps']),int(r['load_ff']))!=st.MAIN or float(r['b_per_6ns'])!=16:
                continue
            tag,d = r['trace'],r['design']
            key = d+('_mw15_cycles' if r['cap_mw']=='15' else '_full_cycles')
            self.assertEqual(totals[tag,key],int(r['cycles']))
            self.assertEqual(totals[tag,'tokens'],int(r['tokens']))
            payload = 'cached_bytes' if d in st.TILED else 'stripe4_bytes'
            self.assertEqual(totals[tag,payload],int(r['payload_bytes']))
            ms = int(r['cycles'])/(float(r['freq_mhz'])*int(r['copies'])*1000)
            self.assertAlmostEqual(ms,float(r['ms']))
            checked += 1
        self.assertEqual(checked,6*len(st.DESIGNS))

    def test_length_groups(self):
        freq={r['design']:float(r['freq_mhz']) for r in st.read(st.OUT/'stripe_trace.csv')
              if r['trace']=='pooled' and (r['source'],int(r['slew_ps']),int(r['load_ff']))==st.MAIN
              and r['cap_mw']=='15' and r['b_per_6ns']=='16'}
        with gzip.open(st.OUT/'stripe_trace_requests.csv.gz','rt',newline='') as f:
            requests = list(csv.DictReader(f))
        groups = st.read(st.OUT/'stripe_trace_lengths.csv')
        for d in set(st.DESIGNS)-set(st.TILED):
            table=[r for r in groups if r['design']==d]
            self.assertEqual(sum(int(r['requests']) for r in table),len(requests))
            for r in table:
                lo,hi = int(r['min_length']),int(r['max_length'])
                rows=[row for row in requests if lo<=int(row['tokens'])<=hi]
                times=[(int(row[d+'_mw15_cycles'])/freq[d],
                        min(int(row[c+'_mw15_cycles'])/freq[c] for c in ('rolling2','cached')))
                       for row in rows]
                self.assertEqual(len(rows),int(r['requests']))
                self.assertEqual(sum(a<b for a,b in times),int(r['faster']))
                self.assertAlmostEqual(sum(b for _,b in times)/sum(a for a,_ in times),
                                       float(r['ratio']))


if __name__=='__main__':
    unittest.main(verbosity=2)
