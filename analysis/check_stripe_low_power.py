"""Independent arithmetic and optional physical Q-net checks for the 15 mW scan."""
import csv
import re
from math import isclose
from collections import Counter
from stripe_low_power import A, S, CONFIG, CANDIDATES, MODES, F, AREA


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def eq(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-10),(a,b)


def inspect(name):
    # The large mapped .v files are optional locally generated artifacts.
    p=A/(name+'.v')
    if not p.exists():
        return False
    nets=re.findall(r'DFF_X1 [^;]+?\.Q\(([^)]+)\)',p.read_text())
    assert len(nets)==CONFIG[name][2],(name,len(nets))
    count=lambda pattern:sum(pattern in x for x in nets)
    if name in CANDIDATES:
        assert count('.kbuf')==384 and count('.qbuf')==192
        assert count('bottom.lanes')==(1264 if name=='lean4' else 1920) and count('.held')==128
        assert count('.maxima')+count('.sums')==512
        assert count('.exponential.')==330*CONFIG[name][4]
        if name=='stripe4':
            assert sum(count('.'+p+'.stage') for p in ['transport','masked_meta','align_second',
                'masked_vector','follow','lead','tag'])==2996
    else:
        n=CONFIG[name][4]
        assert count('.pe.arithmetic.')==n*1168
        assert count('.arithmetic.pipeline.')==n*330
        assert count('.pe.prior')==n*128
    return True


def main():
    assert __debug__, 'Do not use -O for the evidence checks'
    names=[k for k in CONFIG if k in CANDIDATES]
    raw=read(A/'gated_power.csv')
    for name in names:
        raw.extend(read(S/(name+'_power.csv')))
    reference={(r['design'],r['source'],r['slew_ps'],r['incremental_wire_ff']):r for r in raw}
    # 115 clocks per issued slot and one initial prime for cached controls.
    for k,(c,io,_,_,pes,jobs,_) in CONFIG.items():
        if k not in CANDIDATES:
            assert c==io+115*jobs//pes+{'cached':4,'paired2':2}.get(k,1)
    data=lambda suffix:read(S/('stripe_low_power'+suffix+'.csv'))
    rows=data('')
    assert len(rows)==18*len(CONFIG)*len(MODES)
    key=lambda r:(r['source'],r['slew_ps'],r['wire_ff'])
    index={(r['design'],r['mode'],*key(r)):r for r in rows}
    assert len(index)==len(rows)
    bits=Counter()
    for b in data('_bundles'):
        assert 0<=int(b['intervals'])<=int(b['passed'])<=int(b['domains'])*CONFIG[b['design']][0]
        eq(b['blocked_bit_clocks'],int(b['bits'])*(int(b['domains'])*CONFIG[b['design']][0]-int(b['passed'])))
        bits[b['design']]+=int(b['blocked_bit_clocks'])
    for r in rows:
        k=r['design']
        c,io,dff,*_=CONFIG[k]
        a=reference[k,*key(r)]
        eq(float(r['dynamic_nj'])+float(r['clock_avoided_nj'])-float(r['extra_icg_nj']),
           float(a['dynamic_w'])*c*6)
        eq(float(r['leak_mw']),float(a['leakage_w'])*1000+int(r['extra_icgs'])*.00004864726)
        eq(float(r['area_um2']),float(a['gated_area_um2'])+int(r['extra_icgs'])*3.458)
        eq(float(r['cap_nj'])*float(r['cap_jobs_us']),min(15.,float(r['nominal_mw'])))
        if r['mode']=='payload':
            eq(float(r['clock_avoided_nj'])/float(r['clock_nj']),bits[k]/(c*dff))
        if r['mode']=='sram':
            eq(r['nominal_nj'],a['gated_nj'])
    def controls_for(r,area=AREA):
        eligible={'sram',r['mode']}
        if r['mode'] in ('phase_exp','payload'): eligible.add('phase')
        if r['mode']=='payload': eligible.add('phase_exp')
        for name in CONFIG:
            if name in CANDIDATES:
                continue
            for mode in eligible:
                a=index[name,mode,*key(r)]
                for n in (1,2):
                    if float(a['area_um2'])*n<=area+1e-6:
                        yield a,n
    def throughput(a,n,mhz=F):
        # Start with power per copy and solve for its frequency.
        f=min(mhz,(15/n-float(a['leak_mw']))*int(a['cycles'])/float(a['dynamic_nj']))
        return n*max(f,0.)/int(a['cycles'])
    for r in data('_limits'):
        w=index[r['candidate'],r['mode'],*key(r)]
        high=max(throughput(a,n) for a,n in controls_for(r))
        eq(r['control_jobs_us'],high)
        eq(high*float(r['relative_rate']),w['cap_jobs_us'])
        eq(float(r['max_dyn_nj'])*high+float(w['leak_mw']),15)
        eq(float(r['extra_power_margin_mw'])+float(w['leak_mw'])+high*float(w['dynamic_nj']),15)
        old=index[r['candidate'],'sram',*key(r)]
        eq(r['net_saved_nj'],float(old['dynamic_nj'])-float(w['dynamic_nj']))
        if r['min_saving_fraction']:
            eq(float(r['min_saving_fraction'])*float(r['net_saved_nj']),r['min_net_saving_nj'])
            if float(r['min_saving_fraction'])>1:
                assert high>float(w['cap_jobs_us'])
    limits={(r['candidate'],r['mode'],*key(r)):r for r in data('_limits')}
    assert len(limits)==18*len(names)*len(MODES)
    for r in data('_wiring'):
        fits=float(r['area_margin'])>=0
        assert fits==bool(int(r['fits_area']))==bool(r['relative_rate'])==bool(r['max_extra_power_mw'])
        assert float(r['area_margin'])+AREA*.015>=0
        if int(r['fanout'])==24:
            limit=limits[r['candidate'],'payload',r['source'],'30',r['wire_ff']]
            eq(r['relative_rate'],limit['relative_rate'])
            eq(r['max_extra_power_mw'],limit['extra_power_margin_mw'])
    for r in data('_timing'):
        w=index[r['candidate'],r['mode'],*key(r)]
        mhz=float(r['common_fmax'])
        high=max(throughput(a,n,mhz) for a,n in controls_for(r,AREA*float(r['area_factor'])))
        eq(throughput(w,1,mhz),float(r['cap_ratio'])*high)
        eq(r['min_candidate_mhz'],high*int(w['cycles']))
    for r in data('_burst'):
        w=index[r['candidate'],r['mode'],*key(r)]
        t=1/float(r['candidate_jobs_us'])
        active=int(w['cycles'])/F
        if t<1/float(w['cap_jobs_us'])-1e-9:
            assert t+1e-9>=active+float(r['wake_us'])
            energy=(t-active)*float(w['leak_mw'])*float(r['sleep_fraction'])+float(w['nominal_nj'])+float(r['wake_nj'])
            assert energy<=15*t+1e-8
            assert isclose(energy,15*t) or isclose(active+float(r['wake_us']),t)
    for r in data('_rail'):
        w=index[r['candidate'],r['mode'],*key(r)]
        def optimum(a,n):
            ratio=float(r['v_ratio'])
            fraction=float(r['leak_factor'])
            fixed=int(r['ram_fixed'])
            base_energy=float(a['ram_nj'])*fixed
            base_leak=float(a['ram_leak_mw'])*fixed
            low=dict(a,dynamic_nj=base_energy+(float(a['dynamic_nj'])-base_energy)*ratio**2,
                     leak_mw=base_leak+(float(a['leak_mw'])-base_leak)*fraction)
            return max(throughput(a,n),throughput(low,n,float(r['fmax_mhz'])))
        eq(optimum(w,1),r['candidate_jobs_us'])
        eq(max(optimum(a,n) for a,n in controls_for(r)),r['control_jobs_us'])
        assert float(r['candidate_jobs_us'])+1e-9>=float(w['cap_jobs_us'])
        eq(float(r['relative_rate'])*float(r['control_jobs_us']),r['candidate_jobs_us'])
    print('PASS',len(rows),'energy cases,',len(data('_limits')),'control optima,',
          len(data('_burst')),'burst budgets,',len(data('_rail')),'rail comparisons,',
          sum(map(inspect,CONFIG)),'local netlists')


if __name__=='__main__':
    main()
