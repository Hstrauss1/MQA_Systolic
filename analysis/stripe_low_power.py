"""Project eight-token register gating and power limits from SRAM-gated replay.

These are budgets for potential clock-enable policies, separate from an
explicitly synthesized register-gated netlist or a routed timing check.
"""
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from math import ceil, isclose, floor

ROOT = Path(__file__).resolve().parents[1]
A, S = ROOT/'results/asic', ROOT/'results/stationary'
CAP, F = 15., 1000/6
AREA = 2*139461.786
# Nangate45 fakeram45_32x64.lib cell_leakage_power = 78524.900 nW per macro.
RAM_LEAK_MW = .0785249
# cycles, I/O-only cycles, DFF_X1 count, phase domain, #exps, issued exp jobs, phase windows
CONFIG = dict(
    stripe4=(1408,552,9116,8179,2,36,1),
    lean4=(1408,552,4842,3865,1,40,1),
    cached=(3080,776,2942,2336,2,40,4),
    rolling2=(2849,548,2952,2336,2,40,4),
    paired2=(2818,516,3233,2336,2,40,2),
    rolling=(1863,482,5690,4672,4,48,2),
    paired=(1667,516,6036,4672,4,40,1),
    direct=(1667,516,5813,4672,4,40,1))
CANDIDATES = ('stripe4','lean4')
MODES = ('sram','half_io','ideal_io','phase','phase_exp','payload')


def read(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))


def write(suffix, rows):
    rows = list(rows)
    with (S/f'stripe_low_power{suffix}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


@dataclass(frozen=True)
class Engine:
    name: str
    cycles: int
    area: float
    leak: float      # mW
    dyn: float       # nJ/job
    clk: float       # ungated DFF clock nJ/job
    ram: float       # RAM and RAM ICG dynamic nJ/job
    ram_leak: float  # RAM mW
    gates: int = 0
    gate_nj: float = 0.
    saved: float = 0.


def load():
    activity={}
    for name in CONFIG:
        for r in read((S if name in CANDIDATES else A)/f'{name}_activity.csv'):
            activity[name,r['source']]=r
    gates={}
    for r in read(A/'gated_characterization.csv'):
        gates[int(r['slew_ps']),int(r['incremental_wire_ff'])]={k:float(v) for k,v in r.items()}
    inputs={}
    all_power=read(A/'gated_power.csv')
    for candidate in CANDIDATES:
        all_power.extend(read(S/f'{candidate}_power.csv'))
    for g in all_power:
        name,src=g['design'],g['source']
        if name not in CONFIG:
            continue
        a=activity[name,src]
        key=src,int(g['slew_ps']),int(g['incremental_wire_ff'])
        c=CONFIG[name][0]
        assert name not in inputs.get(key,{}),('duplicate sample',name,key)
        assert int(a['sampled_cycles'])==int(g['cycles'])==c
        assert isclose(float(g['reference_mhz']),F)
        assert int(g['clock_pulses'])==int(g['reads'])+int(g['writes'])
        assert (a['output_sha256'],a['ram_reads'],a['ram_writes'])==(g['sha256'],g['reads'],g['writes'])
        clk=c*float(a['clock_fj_cycle'])*1e-6
        ram=c*(float(a['ram_clock_fj_cycle'])+float(a['ram_data_fj_cycle'])+
               float(g['icg_fj_cycle'])-float(g['avoided_clock_fj_cycle']))*1e-6
        dyn=ram+clk+c*sum(float(a[k+'_fj_cycle']) for k in ['logic','charge','data'])*1e-6
        assert isclose(dyn,float(g['dynamic_w'])*1000*c/F)
        inputs.setdefault(key,{})[name]=Engine(name,c,float(g['gated_area_um2']),
            1000*float(g['leakage_w']),dyn,clk,ram,int(g['gates'])*RAM_LEAK_MW)
    assert len(inputs)==18 and all(set(v)==set(CONFIG) for v in inputs.values())
    return inputs,gates


def bundles(name,mode):
    # Width per domain, identical domains, total passed clocks, total on-windows.
    c,idle,dffs,bits,n_exp,issued,windows=CONFIG[name]
    if mode=="phase":
        return [(bits,1,c-idle,windows)]
    exp=[(330,n_exp,5*issued,issued)]
    if mode=="phase_exp":
        return exp+[(bits-330*n_exp,1,c-idle,windows)]
    assert mode=="payload"
    if name=="lean4":
        # One scalar lane now issues twice per visit, including identity ops.
        groups=[(1264,1,c-idle,windows),(144,4,20*32,20*32),(128,1,256,8),
                (64,8,20,20),(32,1,20,20)]
        groups.extend((b,2,40*32,40) for b in (256,256,128))
        groups.extend((b,1,40,40) for b in (96,32,93,95))
        groups.append((31,2,40,40))
        return exp+groups
    if name=="stripe4":
        # Keep tag/valid plumbing and score MACs clocked throughout computation.
        groups=[(1920+1012,1,c-idle,windows),
                (144,4,20*32,20*32), (128,1,256,8), (64,8,20,20),
                (64,9,4*9,4*9), (128,3,4*32*3,4*3),
                (128,6,20*32*6,20*6), (32,8,20*8,20*8)]
        # Both VPUs. Left 20 visits and right 16 after diagonal masking.
        groups.extend((b,2,36*32,36) for b in (256,256,128,31))
        groups.extend((b,2,36,36) for b in (96,32,93,95))
        return exp+groups
    # Shared four-lane arithmetic across all cached variants. Consecutive
    # enabled cycles may merge into a single gate-enable interval.
    groups=[(width,n_exp,beats*issued,edges*issued) for width,beats,edges in (
        (204,32,32),(128,32,32),(128,36,2),(128,65,34),
        (32,1,1),(32,1,1),(32,1,1),(62,1,1),(64,3,3))]
    # Prior U only loaded for nonfirst active keys, m/l written for all active.
    return exp+groups+[(128,n_exp,28*32,28*32),(64,n_exp,36,36)]


def gate(x,mode,icg,fanout=24):
    c,idle,dffs,bits,n_exp,issued,windows=CONFIG[x.name]
    if mode in ('sram','half_io','ideal_io'):
        save=x.clk*idle/c*dict(sram=0,half_io=.5,ideal_io=1)[mode]
        return replace(x,dyn=x.dyn-save,saved=save)
    # 24 DFF_X1 clock pins total 22.79 fF. Use the SRAM ICG's 25 fF
    # characterization. Existing DFF term already includes pin charging.
    gates=stopped=pulses=edges=covered=0
    for width,n,passed,intervals in bundles(x.name,mode):
        assert 0<=intervals<=passed<=n*c
        g=ceil(width/fanout)
        gates+=g*n
        stopped+=(n*c-passed)*width
        pulses+=passed*g
        edges+=intervals*g
        covered+=n*width
    assert 0<covered<=dffs,(x.name,covered,dffs)
    cost=1e-6*(gates*c*icg['ck_fj']+pulses*icg['gck_fj']+
               edges*(icg['e_rise_fj']+icg['e_fall_fj']))
    save=x.clk*stopped/(c*dffs)
    return replace(x,area=x.area+gates*icg['area_um2'],gates=gates,
                   leak=x.leak+gates*icg['leakage_nw']*1e-6,dyn=x.dyn-save+cost,
                   saved=save,gate_nj=cost)


def rail(x,v,leak_factor,macro_fixed):
    fixed=x.ram if macro_fixed else 0.
    retain=x.ram_leak if macro_fixed else 0.
    return replace(x,dyn=fixed+(x.dyn-fixed)*v**2,leak=retain+(x.leak-retain)*leak_factor)


def rate(x,n=1,fmax=F,cap=CAP):
    return min(n*fmax/x.cycles,max(0.,cap-n*x.leak)/x.dyn)


def burst(x,n=1,fmax=F,residual=0.,wake_nj=0.,wake_us=0.,cap=CAP):
    # During a batch, n copies run in sync. Wake cost is per job, above sleep.
    t=x.cycles/fmax
    sleep=x.leak*residual
    energy=x.dyn+(x.leak-sleep)*t+wake_nj
    return max(rate(x,n,fmax,cap),min(n/(t+wake_us),max(0.,cap-n*sleep)/energy))


def best(engines,fn=rate,area=AREA):
    options={f'{n}x{name}':fn(x,n) for name,x in engines.items() if name not in CANDIDATES
             for n in range(1,floor((area+1e-6)/x.area)+1)}
    return max(options.items(),key=lambda z:z[1])


def cases(inputs,gates):
    for (src,slew,load),eng in sorted(inputs.items()):
        for mode in MODES:
            label=dict(source=src,slew_ps=slew,wire_ff=load,mode=mode)
            for name in CANDIDATES:
                yield dict(**label,candidate=name), {k:gate(v,mode,gates[slew,load])
                    for k,v in eng.items() if k==name or k not in CANDIDATES}


def choices(eng,mode,original,icg,fanout=24):
    # Controls may choose to leave out extra cells to fit two tiles.
    both=dict(eng)
    for m in {'phase':['sram'],'phase_exp':['phase','sram'],
              'payload':['phase_exp','phase','sram']}.get(mode,[]):
        for k,x in original.items():
            if k not in CANDIDATES:
                both[k+'_'+m]=gate(x,m,icg,fanout)
    return both


def threshold(eng,kind,name):
    # Maximum remaining leakage for a win, with each control reoptimized.
    def outcome(a):
        ev={}
        for k,x in eng.items():
            part={'all':x.leak,'ram':x.ram_leak,'logic':x.leak-x.ram_leak}[kind]
            ev[k]=replace(x,leak=x.leak-(1-a)*part)
        return rate(ev[name])/best(ev)[1]
    # This sensitivity only uses configurations with one crossing from
    # a win to a loss as retained leakage increases.
    points=[outcome(i/100) for i in range(101)]
    assert sum((a>=1)!=(b>=1) for a,b in zip(points,points[1:]))<=1
    if max(points)<1:
        return ''
    if points[-1]>=1:
        return 1.
    assert points[0]>=1
    lo,hi=0.,1.
    for _ in range(60):
        mid=.5*(lo+hi)
        if outcome(mid)>=1: lo=mid
        else: hi=mid
    return lo


def wiring(inputs,gates):
    # At 30 ps and each wire load, permit every control to stay SRAM-only.
    for (src,slew,load),base in sorted(inputs.items()):
        if slew!=30:
            continue
        icg=gates[slew,load]
        for fanout in (8,12,16,24):
            eng={k:gate(v,'payload',icg,fanout) for k,v in base.items()}
            full=choices(eng,'payload',base,icg,fanout)
            ref,r=best(full)
            # Upper stress for controls: allow shorter cycles up to 200 MHz.
            high,upper=best(full,lambda x,n:rate(x,n,200.),AREA*1.015)
            for name in CANDIDATES:
                w=eng[name]
                fits=w.area<=AREA
                assert w.area<=AREA*1.015
                yield dict(candidate=name,source=src,wire_ff=load,fanout=fanout,
                           added_gates=w.gates,area_margin=AREA-w.area,
                           fits_area=int(fits),control=ref,
                           relative_rate=rate(w)/r if fits else '',fast_control=high,
                           relative_vs_fast=rate(w)/upper,
                           max_extra_power_mw=CAP-w.leak-r*w.dyn if fits else '',
                           max_extra_fast_mw=CAP-w.leak-upper*w.dyn,
                           min_fast_mhz=w.cycles*upper)


def generate():
    inputs,gates=load()
    rows,limits,bursts,dvfs=[],[],[],[]
    counts,timing=[],[]
    for label,eng in cases(inputs,gates):
        w=eng[label['candidate']]
        if label['mode']=='payload' and label['source']=='reuse' and label['slew_ps']==30 and label['wire_ff']==0:
            for name,x in eng.items():
                if name not in CANDIDATES and w.name!='stripe4':
                    continue
                for i,(width,n,passed,intervals) in enumerate(bundles(name,'payload')):
                    counts.append(dict(design=name,bundle=i,bits=width,domains=n,passed=passed,
                        intervals=intervals,blocked_bit_clocks=width*(x.cycles*n-passed)))

        full=choices(eng,label['mode'],inputs[label['source'],label['slew_ps'],label['wire_ff']],
                     gates[label['slew_ps'],label['wire_ff']])
        ref,r=best(full)
        assert w.area<=AREA
        dlim=(CAP-w.leak)/r
        leaklim=CAP-w.dyn*r
        # Compare to the fastest eligible control for this policy, holding
        # gate leakage fixed. Fractions over one mean the projected reduction
        # would be insufficient even with no unmodeled overhead.
        base=inputs[label['source'],label['slew_ps'],label['wire_ff']][w.name]
        net_saving=base.dyn-w.dyn
        need=max(0.,base.dyn-dlim)
        for x in eng.values():
            if x.name not in CANDIDATES and w.name!='stripe4':
                continue
            rr=rate(x)
            rows.append(dict(**{k:v for k,v in label.items() if k!='candidate'},design=x.name,cycles=x.cycles,io=CONFIG[x.name][1],
                area_um2=x.area,extra_icgs=x.gates,extra_icg_nj=x.gate_nj,
                clock_nj=x.clk,clock_avoided_nj=x.saved,dynamic_nj=x.dyn,ram_nj=x.ram,
                leak_mw=x.leak,ram_leak_mw=x.ram_leak,nominal_mw=x.leak+x.dyn*F/x.cycles,
                nominal_nj=x.dyn+x.leak*x.cycles/F,cap_mhz=rr*x.cycles,cap_jobs_us=rr,
                cap_nj=x.dyn+x.leak/rr))
        limits.append(dict(**label,all_max_retained_leakage_fraction='',
            logic_max_retained_leakage_fraction='',ram_max_retained_leakage_fraction='',best=ref,control_jobs_us=r,relative_rate=rate(w)/r,
            net_saved_nj=net_saving,min_net_saving_nj=need,
            min_saving_fraction=need/net_saving if net_saving>0 else '',
            extra_power_margin_mw=CAP-w.leak-r*w.dyn,
            min_candidate_mhz=r*w.cycles,max_dyn_nj=dlim,extra_dyn_cut_nj=w.dyn-dlim,
            cut_fraction=1-dlim/w.dyn,max_leak_mw=leaklim,cap_to_tie_fixed_control_mw=w.leak+r*w.dyn,
            max_rail_ratio_fixed_leak=(dlim/w.dyn)**.5,
            max_logic_rail_fixed_ram=((dlim-w.ram)/(w.dyn-w.ram))**.5))
        if label['slew_ps']!=30 or label['wire_ff']!=0:
            continue
        for area_factor in (1.,1.015):
            for cmax in (100.,125.,150.,F,185.,200.):
                ref,r=best(full,lambda x,n:rate(x,n,cmax),AREA*area_factor)
                b,br=best(full,lambda x,n:burst(x,n,cmax,.1,2.,1.),AREA*area_factor)
                timing.append(dict(**label,area_factor=area_factor,common_fmax=cmax,
                    best=ref,cap_ratio=rate(w,1,cmax)/r,min_candidate_mhz=r*w.cycles,
                    peak_control=b,burst_ratio=burst(w,1,cmax,.1,2.,1.)/br,
                    burst_ratio_fixed_candidate=burst(w,1,F,.1,2.,1.)/br))
            for residual,wake,lat in [(0.,0.,0.),(.1,0.,0.),(.1,2.,1.),(.25,2.,1.)]:
                fn=lambda x,n:burst(x,n,F,residual,wake,lat)
                b,br=best(full,fn,AREA*area_factor)
                wr=fn(w,1)
                t=w.cycles/F
                slack=1/br-t
                margin=CAP/br-(w.dyn+w.leak*t)-residual*w.leak*slack
                min_f=w.cycles*(1-residual)*w.leak/((CAP-residual*w.leak)/br-w.dyn-wake)
                bursts.append(dict(**label,area_factor=area_factor,sleep_fraction=residual,
                    wake_nj=wake,wake_us=lat,best=b,control_jobs_us=br,
                    candidate_jobs_us=wr,relative_rate=wr/br,active_mw=w.leak+w.dyn/t,
                    max_wake_us=slack,max_wake_nj=margin,min_candidate_mhz=max(min_f,w.cycles/(1/br-lat)),
                    max_sleep_mw=(CAP/br-w.dyn-w.leak*t-wake)/slack))
        if label['mode'] not in ('sram','phase_exp','payload'):
            continue
        for kind in ('all','logic','ram'):
            limits[-1][kind+'_max_retained_leakage_fraction']=threshold(full,kind,w.name)
        for fixed in (True,False):
            for v in (.8,.85,.90,.95,1.):
                for leak in (1.,.75,.5):
                    low={k:rail(x,v,leak,fixed) for k,x in full.items()}
                    for mhz in (80,100,125,150,F):
                        # Each competitor can decline the hypothetical lower rail.
                        fn=lambda x,n:max(rate(x,n),rate(rail(x,v,leak,fixed),n,mhz))
                        ref,r=best(full,fn)
                        wr=fn(w,1)
                        dvfs.append(dict(**label,ram_fixed=int(fixed),v_ratio=v,leak_factor=leak,
                            fmax_mhz=mhz,best=ref,control_jobs_us=r,candidate_jobs_us=wr,
                            relative_rate=wr/r,min_candidate_mhz=w.cycles*r,
                            low_rail_max_dyn_nj=(CAP-low[w.name].leak)/r))
    write('_wiring',wiring(inputs,gates))
    write('_timing',timing)
    write('_bundles',counts)
    write('',rows)
    write('_limits',limits)
    write('_burst',bursts)
    write('_rail',dvfs)


if __name__=='__main__':
    generate()
