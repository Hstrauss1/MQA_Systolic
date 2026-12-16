"""Fixed-array, cold-layer energy sensitivity. Reads existing measurements only.

Run with assertions enabled after pipeline_cluster.py and cluster_fused.py.
Each design is provisioned once for the trace. The cap is an average of
back-to-back jobs at one V/f point, not a guarantee about peak current.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict

# Keep replay independent of local timing scripts and their artifacts.
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/cluster'
II = {4:115,8:71}
H, CAP, CTRL, SRAM, Q, MUX = 32,580_000_000_000,5_800_000_000,8*2**20,8192,1862
ASIC = ROOT / 'results/asic'
POWER = ROOT / 'results/power'
RAM_UW, RAM_AREA = 78.5249, 2285.32
# 8 MiB source plus eight rows apiece of Q and raw O, before normalization.
SHARED = (SRAM + 8 * (Q + H*520)) // 256
FMAX = 200.0
TAGS = ('code', 'conv', 'pooled')
KINDS = ('dual', 'paired', 'wave', 'swap')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit_maps():
    """Optional large artifacts. Check named post-map storage and input loads."""
    for w in II:
        m = json.loads((ASIC/f'unit/u{w}.json').read_text())['modules']['cached_pe']
        q = {v['connections']['Q'][0] for v in m['cells'].values() if v['type']=='DFF_X1'}
        signals = {b for name,v in m['netnames'].items() if 'exp_unit.' in name
                   and not name.endswith(('.x','.clk','.exp_in')) for b in v['bits']
                   if isinstance(b,int)}
        assert len(q)=={4:1377,8:2091}[w] and len(signals&q)==330
        print(f'W{w} {len(signals&q)}/{len(q)} registered exp bits')
    assert 110*0.949653<181.885 and 12*1.421162<25<60.73
    assert 2*25<60.73


def audit_small():
    import pipeline_cluster as wave
    # H1 RTL has independent sources, so exclude the H32 parity workaround.
    p = wave.run(16,4,4)
    for source in ('baseline','reuse'):
        a,b = (select(read(OUT/f'{d}.csv'),source=source,protocol='independent',stalls=0)
               for d in ('compact','dual16'))
        assert a['output_sha256']==b['output_sha256']
        assert a['raw_words']==b['raw_words']=='2080'
        assert int(a['active_head_keys'])*H==p['active_head_keys']
        assert int(a['slots'])==p['slots']==34
        assert int(a['source_reads'])==64*p['source']==2752
        assert int(a['link_reads'])==int(a['link_writes'])==64*p['relay']==5568
        assert int(b['source_reads'])==4608


def select(rows, **kw):
    r, = [r for r in rows if all(r[k] == str(v) for k,v in kw.items())]
    return r


def calibrate():
    from cluster_trace import costs
    # fJ/cycle maps for two complete traces and three small arrays.
    maps = {k:read(ASIC/f'{k}_activity.csv') for k in ('rolling','direct','paired')}
    def avg(k,*fields):
        return mean(sum(float(r[f]) for f in fields) for r in maps[k])
    def nonclock(k):
        return avg(k,'logic_fj_cycle','charge_fj_cycle','data_fj_cycle')
    for src in ('baseline','reuse'):
        a,b = (select(maps[k],source=src) for k in ('direct','paired'))
        assert a['output_sha256']==b['output_sha256']
        assert a['cycles']==b['cycles']=='1667' and a['ram_reads']==b['ram_reads']=='5376'
        assert int(b['ram_writes'])-int(a['ram_writes'])==21*64
    assert all(r['cycles']=='1863' for r in maps['rolling'])
    bank = [r for r in read(ASIC/'gated_banks.csv') if r['design']=='paired'
            and r['source']=='baseline' and 'synchronous_relay' in r['bank']]
    assert len(bank)==6 and sum(int(r['writes']) for r in bank)==21*64
    assert sum(int(r['reads']) for r in bank)==18*64
    # Differencing direct vs paired also changes central-address switching.
    # Treat the whole observed nonclock difference as an added relay charge.
    extra_pj = (nonclock('paired')-nonclock('direct'))*1667/21/1000
    link_ck = (avg('paired','clock_fj_cycle')-avg('direct','clock_fj_cycle'))/3000
    link_uw = ((avg('paired','leakage_w')-avg('direct','leakage_w'))*1e6-6*RAM_UW)/3
    data = avg('paired','ram_data_fj_cycle')*1667/(5376+4416)/1000
    gates = read(ASIC/'gated_characterization.csv')
    g = select(gates,slew_ps=30,incremental_wire_ff=0)
    two = select(gates,slew_ps=30,incremental_wire_ff=25)
    ram, gck = float(g['ram_clock_fj']), float(g['gck_fj'])
    en = float(g['e_rise_fj'])+float(g['e_fall_fj'])
    # Worst-toggle CE up/down per passed clock. The second load's charging
    # is already included by RAM clock capacitance. Avoid counting it twice.
    pulse = data+(ram+gck+en)/1000
    pair_pulse = data+(ram+(float(two['gck_fj'])-25*1.1**2+en)/2)/1000
    pe = read(ASIC/'unit/area.csv')
    m = select(read(POWER/'internal/c4_parts.csv'),keys=24,slew_ps=30,cell='MUX2_X1')
    # Internal energy per MUX event plus a hypothetical 5fF load, 50% rises.
    mux = float(m['energy_fj'])/float(m['events'])+0.5*5*1.1**2
    out = {}
    for w in II:
        i = select(read(POWER/f'internal/c{w}.csv'),keys=24,slew_ps=30)
        a = select(read(POWER/'repeat.csv'),design=f'c{w}',keys=24)
        j = select(pe,width=w)
        active = float(i['subtotal_pj'])-float(a['leakage_pj'])-float(i['ck_internal_pj'])-float(a['clock_pin_pj'])
        if w==4:
            # Normalize to full rolling RTL including steering around the PEs.
            ref = active
            ck4 = avg('rolling','clock_fj_cycle')/4000
            logic4 = (avg('rolling','leakage_w')*1e6 - 28*RAM_UW)/4
        ck = ck4*int(j['registers'])/int(select(pe,width=4)['registers'])
        out[w] = dict(lanes=w,arithmetic_pj=active,active_pj=active/ref*nonclock('rolling')*1863/36000,
            clk_pj=ck,pe_logic_uw=logic4*float(j['logic_um2'])/float(select(pe,width=4)['logic_um2']),
            pe_banks=int(j['macro_count']),relay_clock_pj=link_ck*w/4,relay_logic_uw=link_uw*w/4,
            relay_data_pj=extra_pj,mux_fj=mux,access_pj=pulse,paired_access_pj=pair_pulse,
            gate_clock_pj=float(g['ck_fj'])/1000,gate_uw=float(g['leakage_nw'])/1000,
            gate_um2=float(g['area_um2']),ram_pj=ram/1000,ram_data_pj=data,
            logic_uw_um2=logic4/float(select(pe,width=4)['logic_um2']),
            exp_bits=330,reg_count=int(j['registers']),source_um2=costs(w)[1]/1000,
            exp_ck_pj=float(read(POWER/'internal/clock.csv')[0]['ck_total_fj'])/1000,
            exp_bundle_pj=(6*(gck+25*1.1**2+12*(8.823172+7.351402))+en)/1000)
    return out


def geometry(w,kind,c,k):
    from cluster_trace import area, costs
    link = kind!='dual'
    groups = c*H
    banks = groups*k['pe_banks']
    relays = c+1 if link else 0
    local = relays*w//2
    # One ICG drives a pair of U banks with identical CE. W4 has a solo Q.
    icg = 2*groups+local
    selectors = (2+(kind=='swap'))*32*w*c if kind in ('wave','swap') else 0
    if kind=='paired':
        base = area(w,c,4) + costs(w)[2]  # reserve parity bank
        selectors = (base-area(w,c,0)-(c+1)*costs(w)[2])//MUX
    else:
        base = area(w,c,0)+relays*costs(w)[2]+selectors*MUX
    core = base/1000 + icg*k['gate_um2']
    single = base/1000 + (banks+local)*k['gate_um2']
    bundle = groups//4
    gated = core+bundle*(k['gate_um2']+12*1.330)
    return dict(lanes=w,design=kind,columns=c,pe_banks=banks,relay_banks=local,icgs=icg,
                muxes=selectors,core_mm2=core/1e6,slack_um2=CAP/1000-core,
                single_icg_slack_um2=CAP/1000-single,
                exp_groups=bundle,exp_core_mm2=gated/1e6,exp_slack_um2=CAP/1000-gated,
                shared_mm2=SHARED*(RAM_AREA+k['gate_um2'])/1e6)


def counts():
    from cluster_trace import pair_counts
    paired = {(int(r['lanes']),int(r['tokens'])):r for r in read(OUT/'trace_fused_lengths.csv')}
    summaries = read(OUT/'pipeline_summary.csv')
    totals = defaultdict(lambda:defaultdict(int))
    for r in read(OUT/'pipeline_lengths.csv'):
        w,n,c,b = (int(r[f]) for f in ('lanes','tokens','columns','dual_columns'))
        p = paired[w,n]
        assert int(p['dual_columns'])==b and int(p['columns'])==c
        assert p['dual']==r['dual'] and p['paired']==r['paired']
        assert int(r['active_head_keys'])==H*n*(n+1)//2
        assert int(r['dram_bytes'])==n*(2*Q+512)
        a = pair_counts(n,c,4)
        par = int(p['pair_stage_tokens'])
        for kind in KINDS:
            if kind=='dual':
                clocks,source = int(r['dual']),int(r['dual_kv_rd64'])//64
                assert int(r['dual_kv_wr64'])==64*n
                rd = wr = 0
            elif kind=='paired':
                clocks,source = int(p['paired']),a['pair_source']
                rd,wr = a['queue_reads']+par,a['queue_writes']+par
                assert int(p['pair_kv_rd64'])==64*(source+rd)
                assert int(p['pair_kv_wr64'])==64*(n+wr)
            else:
                clocks,source = int(r['cycles']),int(r['source'])
                rd = int(r['relay'])+int(r['stage'])
                wr = rd if kind=='wave' else int(r['swap_writes'])+int(r['stage'])
                assert 0<=wr<=rd and int(r['kv_rd64'])==64*(source+rd)
                assert int(r['swap_kv_wr64' if kind=='swap' else 'kv_wr64'])==64*(n+wr)
            for t in TAGS:
                weight = int(r[t])
                row = totals[w,t,kind]
                for f,v in dict(requests=1,tokens=n,cycles=clocks,keys=H*n*(n+1)//2,source=source,
                                relay_reads=rd,relay_writes=wr,
                                staged=int(p['pair_staged'])*c if kind=='paired' else 0).items():
                    row[f] += weight*v
    for (w,t,kind),r in totals.items():
        s = select(summaries,lanes=w,trace=t)
        assert r['keys']==int(s['sum_active_head_keys'])
        assert r['cycles']==int(s[{'dual':'sum_dual','paired':'sum_paired'}.get(kind,'sum_cycles')])
    return totals


def energy(k,g,r,trace,idle,wire,exp):
    """Energy in mJ per request. All signals and clocks at 1.1V."""
    w,c,kind = g['lanes'],g['columns'],g['design']
    clocks,n,keys = r['cycles'],r['tokens'],r['keys']
    pe_cycles = clocks*H*c
    busy = keys*II[w]
    assert busy<=pe_cycles
    # Per head-key: 32 Q reads, 64 U reads (except first), 64 U writes.
    # Extraction restores 64 reads per row. Q install costs 32 writes.
    state = 160*keys+32*H*n
    # W4 Q accesses hit the single bank. The U banks share CE.
    single = 32*(keys+H*n) if w==4 else 0
    rd,wr = r['relay_reads'],r['relay_writes']
    positions = c+1 if kind!='dual' else 0
    # Keep link logic on all reads even when swap suppresses writes.
    mux_per_token = 3 if kind in ('paired','swap') else 2
    scale = 1e-9/r['requests']
    shared_pulses = 64*(r['source']+n)+2*(Q//8)*r['staged']+2*(Q+H*520)//8*n
    charged = busy+idle*(pe_cycles-busy)
    # One shared EXP_WAIT clock enable for four lockstep heads. Allow all
    # six clocks including consume. No charge credit for logic or D activity.
    saved = k['exp_bits']*k['exp_ck_pj']*(charged-6*keys)
    added = g['exp_groups']*clocks*k['gate_clock_pj']+keys/4*k['exp_bundle_pj']
    e = dict(
        arithmetic=wire*k['active_pj']*keys,
        reg_clock=k['clk_pj']*charged-exp*saved,
        exp_tree=exp*added,
        state=k['access_pj']*single+k['paired_access_pj']*(state-single)+2*c*H*k['gate_clock_pj']*clocks,
        common=shared_pulses*k['access_pj']+SHARED*k['gate_clock_pj']*clocks+
               4*4096*clocks*k['clk_pj']/k['reg_count'],
        relay_sram=64*(rd+wr)*k['access_pj']+g['relay_banks']*k['gate_clock_pj']*clocks,
        relay_logic=wire*rd*(k['relay_data_pj']+mux_per_token*4096*0.5*k['mux_fj']/1000),
        relay_clock=k['relay_clock_pj']*positions*clocks)
    # Control and four common KV source registers use a logic-density proxy.
    leak = (c*H*k['pe_logic_uw']+(g['pe_banks']+g['relay_banks']+SHARED)*RAM_UW+
            (g['icgs']+SHARED)*k['gate_uw']+positions*k['relay_logic_uw']+
            exp*g['exp_groups']*(k['gate_uw']+12*0.030558215)+
            ((CTRL+g['muxes']*MUX)/1000+k['source_um2'])*k['logic_uw_um2'])*1e-6
    relay = sum(e[f] for f in e if f.startswith('relay'))*scale
    dynamic = sum(e.values())*scale
    ms = clocks/(r['requests']*1000*FMAX)
    return dict(trace=trace,lanes=w,design=kind,idle=idle,wire=wire,exp_gate=exp,columns=c,**r,
                occupancy=busy/pe_cycles,**{f+'_mj':v*scale for f,v in e.items()},
                relay_mj=relay,dynamic_mj=dynamic,leak_w=leak,nominal_ms=ms,
                nominal_w=leak+dynamic/ms,nominal_mj=dynamic+leak*ms)


def elapsed(r,watts,mult=1):
    assert watts>r['leak_w']
    dyn = r['dynamic_mj']+(mult-1)*r['relay_mj']
    return max(r['nominal_ms'],dyn/(watts-r['leak_w']))


def inputs():
    import cluster_trace as ct
    import pipeline_cluster as wave
    assert (II,H,CAP,CTRL,SRAM,Q,MUX)==(ct.II,ct.H,ct.CAP,ct.CTRL,ct.SRAM,ct.Q,ct.MUX)
    audit_small()
    k = calibrate()
    totals = counts()
    shapes = {}
    for w in II:
        for kind in KINDS:
            c = ct.fit(w,0) if kind=='dual' else wave.capacity(w)
            g = geometry(w,kind,c,k[w])
            assert g['exp_slack_um2']>=0 and geometry(w,kind,c+1,k[w])['slack_um2']<0
            shapes[w,kind] = g
    cached = select(read(ASIC/'placement_costs.csv'),design='cached')
    raw = select(read(ASIC/'equal_power.csv'),design='cached',stage='unplaced_no_wire')
    stress = float(cached['input_10pct_w'])/float(raw['total_w'])
    return [dict(trace=t,lanes=w,design=d,stress=stress,
                 **{'count_'+f:v for f,v in r.items()},
                 **{'cal_'+f:v for f,v in k[w].items()},
                 **{'geom_'+f:v for f,v in shapes[w,d].items()})
            for (w,t,d),r in totals.items()]


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--replay',action='store_true',help='only require frontier_inputs.csv')
    args.add_argument('--audit-maps',action='store_true',help='also check local mapped PE JSON')
    a = args.parse_args()
    if a.audit_maps:
        audit_maps()
    path = OUT/'frontier_inputs.csv'
    if not a.replay:
        write(path,inputs())
    def group(prefix):
        return {f[len(prefix):]:json.loads(v) if not v.isalpha() else v
                for f,v in row.items() if f.startswith(prefix)}
    totals,k,shapes = {},{},{}
    for row in read(path):
        w,t,d = int(row['lanes']),row['trace'],row['design']
        totals[w,t,d] = group('count_')
        k[w] = group('cal_')
        shapes[w,d] = group('geom_')
        stress = float(row['stress'])
    assert len(totals)==len(TAGS)*len(KINDS)*len(II)
    breakdown, comparison, crosses = [], [], []
    for t in TAGS:
        for idle,wire,exp in ((1,1,0),(0.5,1,0),(0,1,0),(1,stress,0),(1,1,1),(0.5,1,1),(1,stress,1)):
            rows = {(w,d):energy(k[w],shapes[w,d],totals[w,t,d],t,idle,wire,exp) for w,d in shapes}
            breakdown.extend(rows.values())
            for d in KINDS:
                a,b = rows[4,d], rows[8,d]
                # Exact breakpoints of the two max(floor, E/(cap-L)) curves.
                trials = [a['leak_w']+a['dynamic_mj']/b['nominal_ms'],
                          b['leak_w']+b['dynamic_mj']/a['nominal_ms']]
                if b['dynamic_mj']!=a['dynamic_mj']:
                    trials.append((a['dynamic_mj']*b['leak_w']-b['dynamic_mj']*a['leak_w'])/
                                  (a['dynamic_mj']-b['dynamic_mj']))
                def winner(power):
                    return 4 if elapsed(a,power)<elapsed(b,power) else 8
                pts = sorted(set(x for x in trials if 60<x<150 and winner(x-.0001)!=winner(x+.0001)))
                assert len(pts)<=2 and (winner(60)!=winner(150))==bool(len(pts)%2)
                crosses.append(dict(trace=t,design=d,idle=idle,wire=wire,exp_gate=exp,
                    winner_at_60w=winner(60),first_w=pts[0] if pts else '',
                    second_w=pts[1] if len(pts)>1 else '',winner_at_150w=winner(150)))
            for cap in (60,75,90,100,105,110,120,150):
                dual = min((rows[w,'dual'] for w in II),key=lambda r:elapsed(r,cap))
                target = elapsed(dual,cap)
                for (w,d),r in rows.items():
                    available = (cap-r['leak_w'])*target-r['dynamic_mj']
                    crossover = (1+available/r['relay_mj'] if r['relay_mj'] and
                                 r['nominal_ms']<target else '')
                    matched = elapsed(rows[w,'dual'],cap)
                    tie_width = (1+((cap-r['leak_w'])*matched-r['dynamic_mj'])/r['relay_mj']
                                if r['relay_mj'] and r['nominal_ms']<matched else '')
                    for mul in ((1,) if d=='dual' else (0,1,2,4,8)):
                        ms = elapsed(r,cap,mul)
                        mj = r['dynamic_mj']+(mul-1)*r['relay_mj']+ms*r['leak_w']
                        assert mj/ms<=cap+1e-6
                        comparison.append(dict(trace=t,idle=idle,wire=wire,exp_gate=exp,cap_w=cap,lanes=w,design=d,
                            relay_mult=mul,ms=ms,mhz=FMAX*r['nominal_ms']/ms,watts=mj/ms,mj=mj,
                            dual_lanes=dual['lanes'],best_dual_ms=target,
                            faster_pct=100*(target/ms-1),
                            matched_width_faster_pct=100*(matched/ms-1),matched_width_tie=tie_width,
                            relay_mult_tie=crossover,extra_dynamic_mj_to_tie=available if r['nominal_ms']<target else ''))
    for name,rows in [('calibration',list(k.values())),('area',list(shapes.values())),
                      ('energy',breakdown),('sweep',comparison),('crossovers',crosses)]:
        write(OUT/f'frontier_{name}.csv',rows)
    print(f'Validated {len(breakdown)} component estimates and {len(comparison)} power-cap scenarios')


if __name__=='__main__':
    main()
