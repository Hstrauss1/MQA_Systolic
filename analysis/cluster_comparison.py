"""Pair matched ASIC experiments. Keep numerical replay separate from vectorless STA."""
from pathlib import Path
import csv
import math
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/cluster'
ASIC = ROOT/'results/asic'
FREQ = 1000/6
PAIRS = (('linked','cached'), ('banked','cached'), ('gated_rolling','gated_direct'),
         ('gated_dual','gated_cluster'), ('gated_dual','gated_overlap'),
         ('gated_dual_fused','gated_fused'), ('gated_dual16','gated_compact'),
         ('gated_dual16','gated_compact_swap'), ('gated_dual16','gated_compact_direct'),
         ('gated_h4_dual','gated_h4_direct'), ('carry0','carry2'), ('paired2','carry2'))
REFERENCE = dict(cluster='pair',direct='pair',rolling='pair',overlap='overlap',
                 fused='fused',dual='dual',dual_fused='dual_fused',rolling2='many',paired2='many')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    if rows:
        with (OUT/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def reference(name):
    name=name.removeprefix('cg_')
    name=name.removeprefix('core1050_')
    if name in ('paged_wave','paged_overlap','expanded_cache'):
        rows=read(ASIC/f'{name}_reference.csv')
        assert {r['source'] for r in rows}=={'baseline','reuse'}
        assert all(r['tokens']=='8' and r['pages']=='3' and r['heads']=='1' for r in rows)
        cycles,={int(r['cycles']) for r in rows}
        return cycles,{r['source']:r['output_sha256'] for r in rows}
    if name in ('score4','stripe4','lean4'):
        rows=read(ASIC/f'{name}_reference.csv')
        assert {r['source'] for r in rows}=={'baseline','reuse'}
        assert all(r['tokens']=='8' and r['heads']=='1' and r['cycles']=='1408' for r in rows)
        return 1408,{r['source']:r['output_sha256'] for r in rows}
    if name in ('carry0','carry2'):
        mode='serial' if name=='carry0' else 'stagger'
        rows=read(ROOT/'results/stationary/refill.csv')
        traces={r['source']:r for r in rows if r['mode']==mode and r['source'] in ('baseline','reuse')
                and r['n']=='8' and r['stall']=='0' and r['kv_gap']=='1'}
        assert set(traces)=={'baseline','reuse'}
        assert len({r['clocks'] for r in traces.values()})==1
        return int(traces['baseline']['clocks']), {s:r['output_sha256'] for s,r in traces.items()}
    base=name.removeprefix('gated_')
    if base in ('compact','dual16','compact_swap','compact_direct','h4_direct','h4_dual'):
        path=OUT/(base+'.csv')
    elif base in REFERENCE:
        path=ASIC/('rtl_'+REFERENCE[base]+'.csv')
    else:
        path=ASIC/'rtl.csv'
    rows=read(path)
    key={'direct':'paired','cluster':'paired','banked':'linked'}.get(base,base)+'_cycles'
    n=16 if base in ('compact','dual16','compact_swap','compact_direct','h4_direct','h4_dual') else 8
    traces={r['source']:r for r in rows if int(r['tokens'])==n}
    assert set(traces)=={'baseline','reuse'}
    assert len({r[key] for r in traces.values()})==1
    assert all(int(r['window_start'])+n==2048 and int(r['head'])==0 for r in traces.values())
    return int(traces['baseline'][key]), {s:r['output_sha256'] for s,r in traces.items()}


def collect():
    # Pick the most recent completed implementation per case. All attempts
    # are separately archived. Repeated gate characterizations must agree.
    power={}
    route={}
    for path in sorted(OUT.glob('energy_[0-9]*.csv')):
        for r in read(path):
            name=r['design']
            cycles,_=reference(name)
            assert int(r['cycles'])==cycles and re.fullmatch('[0-9a-f]{64}',r['netlist'])
            assert int(r['gates']) in (28,34,44,50,80)
            if name in power:
                for k in ('netlist','cycles','gates','reads','writes','area_um2',
                          'baseline_w','reuse_w','leakage_w'):
                    assert r[k]==power[name][k],(name,k)
            power[name]=r
    gates=read(ASIC/'gated_power.csv')
    for base in ('rolling','direct'):
        case='gated_'+base
        cycles,hashes=reference(case)
        group={r['source']:r for r in gates if r['design']==base
               and float(r['slew_ps'])==30 and float(r['incremental_wire_ff'])==0}
        r=group['baseline']
        assert all(group[s]['sha256']==h and int(group[s]['cycles'])==cycles for s,h in hashes.items())
        power[case]=dict(design=case,cycles=cycles,area_um2=r['gated_area_um2'],
                         leakage_w=r['leakage_w'],baseline_w=r['total_w'],reuse_w=group['reuse']['total_w'],
                         run='local')
    for path in sorted(OUT.glob('native_[0-9]*.csv')):
        for r in read(path):
            if r['complete']!='1':
                continue
            assert r['stage']=='power' and r['routed']=='1' and r['drvs']=='0'
            assert math.isclose(float(r['total_w']),sum(float(r[k+'_w']) for k in
                                ('internal','switching','leakage')),rel_tol=1e-4)
            r['cycles']=reference(r['design'])[0]
            route[r['design']]=r
    return power,route


def compare(a,b,kind):
    assert reference(a['design'])[1]==reference(b['design'])[1]
    ca,cb=[int(r['cycles']) for r in (a,b)]
    la,lb=[float(r['leakage_w']) for r in (a,b)]
    aa,ab=[float(r['area_um2']) for r in (a,b)]
    pa,pb=[max(float(r['baseline_w']),float(r['reuse_w'])) if kind=='gated'
           else float(r['total_w']) for r in (a,b)]
    assert min(pa,pb)>max(la,lb)>0
    cap=min(pa,pb)
    fa=FREQ*(cap-la)/(pa-la)
    fb=FREQ*(cap-lb)/(pb-lb)
    # The lower-power design can run at the original frequency. A single
    # tile of either type fits the same core. No fractional tiles are sold.
    assert math.isclose(max(fa,fb),FREQ)
    rate=(ca/cb)*(fb/fa)
    timing='unverified'
    if kind=='spef':
        timing='nonnegative_on_timed_paths' if all(float(r['hold_ns'])>=0 and
                     float(r['setup_ns'])>=0 for r in (a,b)) else 'violations'
    return dict(method=kind,reference=a['design'],candidate=b['design'],
        reference_run=a['run'],candidate_run=b['run'],reference_cycles=ca,candidate_cycles=cb,
        cycles_saved_pct=100*(1-cb/ca),uncapped_rate=ca/cb,
        reference_area_um2=aa,candidate_area_um2=ab,core_um2='' if 'h4_' in a['design'] else 840**2,
        reference_mw=pa*1000,candidate_mw=pb*1000,cap_mw=cap*1000,
        reference_mhz=fa,candidate_mhz=fb,reference_us=ca/fa,candidate_us=cb/fb,
        capped_rate=rate,capped_gain_pct=100*(rate-1),energy_ratio_at_6ns=pb*cb/(pa*ca),
        area_normalized_rate_at_6ns=(ca/cb)*(aa/ab),
        cap_mw_to_match_reference_at_6ns=1000*(lb+(pb-lb)*cb/ca),
        timing_at_6ns=timing)


def main():
    energy,physical=collect()
    rows=[]
    for kind,records in [('gated',energy),('spef',physical)]:
        for a,b in PAIRS:
            if (kind=='gated' and not a.startswith('gated_')) or (kind=='spef' and 'h4_' in a):
                continue
            if a not in records or b not in records:
                print('Missing',kind,a,b)
                continue
            r=compare(records[a],records[b],kind)
            rows.append(r)
            print(kind,b,'vs',a,'raw %.5fx cap %.3fmW %.5fx timing %s' %
                  (r['uncapped_rate'],r['cap_mw'],r['capped_rate'],r['timing_at_6ns']))
    write('matched_tiles.csv',rows)


if __name__=='__main__':
    main()
