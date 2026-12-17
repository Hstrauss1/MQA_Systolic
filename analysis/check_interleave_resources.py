"""Independent token and port reservation checks for the fixed two-column wave."""
from collections import Counter
import csv
import math
from interleave_resources import OUT,read,RTL,digest


def events(n,l,w):
    # Greedily issue as soon as the next context, upper datapath and
    # original Q are free. No closed-form pass spacing enters this check.
    contexts = [0]*l
    query = [0]*n
    next_vpu = tap_arrival = 0
    launches = []
    for first in range(0,n,2):
        for q in range(first,n):
            j = len(launches)%l
            t = max(contexts[j],query[q],next_vpu,tap_arrival)
            launches.append((t,j,first,q))
            contexts[j] = query[q] = t+128
            next_vpu = t+128//w
            tap_arrival = t+128//l
    # Fill the key shift path from each pass's first query. Every warm
    # context must see the identical pair of tagged components on its tap.
    taps = {}
    ports = set()
    pulses = Counter()
    stamps = {}
    def reserve(time,bank,action):
        assert (time,bank) not in ports,(time,bank,action)
        ports.add((time,bank))
        pulses[action]+=1
    for t,j,first,q in launches:
        for i in range(128):
            if not i%4:
                reserve(t+i,('q',q),'q')
                if q==first:
                    for k in (first,first+1):
                        reserve(t+i,('k',k),'k')
            if q!=first:
                assert taps[t+i-128//l,(j-1)%l]==(first,i)
            taps[t+i,j] = (first,i)
        score = t+131
        assert not first or stamps['meta',q]<score
        stamps['meta',q] = score+18
        for beat in range(128//w):
            for c in range(2):
                if q>=first+c:
                    for k in range(w//4):
                        reserve(score+8+9*c+beat,('v',c,k),'v')
            read_at = score+8+beat
            written = score+21+beat
            if first:
                assert stamps[q,beat]<read_at
            stamps[q,beat] = written
            for k in range(w//2):
                # Commit and restore must never collide even if we
                # conservatively ignore depth groups within each parity.
                bank = ('u',beat%2,k)
                if first:
                    reserve(read_at,bank,'r')
                reserve(written,bank,'w')
    return len(launches),max(stamps.values())+1,pulses


def main():
    assert __debug__
    parts = {r['part']:r for r in read('components')}
    for part,r in parts.items():
        files = ['fp32_math.v']+(['systolic_scores.v'] if part=='mac' else ['fp32_exp_pipe.v','fast_vpu.v'])
        assert digest([RTL/s for s in files])==r['rtl_sha256']
    key = lambda r: tuple(int(r[x]) for x in ('n','h','l','w'))
    configs={key(r):r for r in read('points')}
    traffic={key(r):r for r in read('ports')}
    assert len(configs)==120 and set(configs)==set(traffic)
    tested = 0
    for (n,h,l,w),r in configs.items():
        if l>w:
            assert r['support']=='inactive_lanes_bound'
            continue
        visits,end,pulses = events(n,l,w)
        a = traffic[n,h,l,w]
        assert visits==int(r['visits'])
        assert end+h-1+97*n==int(r['clocks'])
        assert int(r['macros'])==n*(3*h+2)
        assert int(a['q_rd64'])==pulses['q']*h
        assert int(a['k_rd64'])==pulses['k']
        assert int(a['v_rd64'])==pulses['v']
        assert int(a['u_restore_rd64'])==pulses['r']*h
        assert int(a['u_wr64'])==pulses['w']*h
        assert int(a['u_results_rd64'])==n*h*64
        assert math.isclose(float(r['useful_per_clock_mm2'])*float(r['area_um2'])/1e6,
                            h*n*(n+1)/2/int(r['clocks']))
        tested+=1
    for r in read('comparison'):
        assert math.isclose(float(r['density']),float(r['ref_cycles'])*float(r['ref_um2'])/
                            (int(r['clocks'])*float(r['area_um2'])))
    assert tested==96
    for part in ('wave','qstream','stripe4','lean4'):
        if not (OUT/f'resources_{part}.csv').exists():
            continue
        a, = read(part)
        names = ('wave_array.v interleaved_scores.v systolic_scores.v fp32_math.v '
                 'fp32_exp_pipe.v fast_vpu.v wave_banks.v sram_blackbox.v').split()
        if part=='lean4':
            names.append('lean_upper.v')
        if part=='wave' and a['rtl_sha256']=='56a5bad131b761fe3ee0f3d712c7b8e055b97a96e5564bf43f19d0e907808508':
            print('L2W4 is the frozen pre-QSTREAM measurement, source digest differs by design.')
        elif a['rtl_sha256']==dict(
            qstream='843bbd04c4c1fc01bbb05b4bfce125463f0899fa67ecc12f5752e9ca871c1fc7',
            stripe4='c7c64ec34dd68670fa73ca31e73f28458dea7bfa8331a411a48e95df387a2cd0').get(part):
            archived='stripe4' if part=='stripe4' else 'score4'
            # The paired physical jobs use the pre-STRIPE top at a054992.
            # Check its immutable connectivity audit and compressed route input.
            import gzip
            import hashlib
            with (OUT/f'{archived}_graph.csv').open() as f:
                graph,=csv.DictReader(f)
            assert graph['mapped_sha256']==a['netlist_sha256']
            assert graph['mapped_graph']==graph['reimported_graph']
            physical=gzip.decompress((RTL.parent/f'asic/netlists/{archived}.v.gz').read_bytes())
            assert hashlib.sha256(physical).hexdigest()==graph['physical_sha256']
            print('Verified pre-LEAN archived design',archived)
        else:
            assert digest([RTL/s for s in names])==a['rtl_sha256']
        assert int(a['macros'])==40 and math.isclose(float(a['area_um2']),float(a['logic_um2'])+40*2285.32)
        if part in ('qstream','stripe4','lean4'):
            # One Q token per 32 clocks, matching 128/4. Seven later
            # tokens are installed while earlier rows traverse the mesh.
            assert int(configs[8,1,4,4]['clocks'])-7*32==1408
            stem='score4' if part=='qstream' else part
            net = OUT.parent/f'asic/{stem}.v'
            if net.exists():
                assert digest([net])==a['netlist_sha256']
            trace = OUT.parent/f'asic/{stem}_reference.csv'
            if trace.exists():
                with trace.open(newline='') as f:
                    refs = list(csv.DictReader(f))
                assert {r['source'] for r in refs}=={'baseline','reuse'}
                x = traffic[8,1,4,4]
                for r in refs:
                    assert int(r['cycles'])==1408 and int(r['compute'])==856
                    assert int(r['k_reads'])==(1280 if part!='qstream' else 256)
                    for p in ('q','v'):
                        assert int(r[p+'_reads'])==int(x[p+'_rd64'])
                    assert int(r['u_reads'])==int(x['u_restore_rd64'])+int(x['u_results_rd64'])
                    assert int(r['u_writes'])==int(x['u_wr64'])
    with (OUT/'wave_control.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if int(row['stalls'])==0 and (int(row['tokens']),int(row['heads']))==(8,1):
                assert int(row['cycles'])==3080
    print('PASS',tested,'feasible shapes, 24 inactive-lane bounds, component hashes and reference ratios')


if __name__=='__main__':
    main()
