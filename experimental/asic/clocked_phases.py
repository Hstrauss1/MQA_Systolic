"""Charge actual subwindows from the mapped N8 traces, including gate clocks."""
import argparse
import math
from clocked_replay import OUT, STUDY, Simulator, read, save, characterize, FREQ
from replay_net import dff_cost

# Half-open cycle indices, origin = first accepted KV beat. Select fully
# occupied, non-initial key slots on the last tile of each rolling control.
INTERVALS={
    'lean4':dict(whole=(0,1408),fill=(0,256),first_q=(256,288),issue=(288,1144),
                 dense=(544,864),late=(736,864),drain=(992,1144),output=(1144,1408)),
    'rolling':dict(whole=(0,1863),fill=(0,256),dense=(910+115,910+5*115)),
    'rolling2':dict(whole=(0,2849),fill=(0,256),dense=(1896+115,1896+7*115)),
    'cached':dict(whole=(0,3080),fill=(0,256),dense=(2094+115,2094+7*115)),
}
TABLE={'lean4':'lean4_reference','rolling':'rtl_pair','rolling2':'rtl_many','cached':'rtl'}


def price(sim,cell,start,end):
    before,a=sim.windows[start]
    after,b=sim.windows[end]
    toggles=after-before
    n=end-start
    v2=sim.voltage**2
    factors={c:math.ceil(sim.fanout[c]/24) for c in sim.enable}
    passed=sim.fanout[sim.clk]*n+sum(sim.fanout[c]*(b[c]-a[c]) for c in factors)
    pulses=sum(factors[c]*(b[c]-a[c]) for c in factors)
    changes=sum(factors[c]*int(toggles[sim.enable[c]]) for c in factors)
    extras=sum((factors[c]-1)*int(toggles[sim.enable[c]]) for c in factors)
    overhead=(n*sum(factors.values())*cell['ck_fj']+pulses*cell['gck_fj']+
              changes*max(cell['E_rise'],cell['E_fall'])+extras*.5*v2*cell['ecap_ff'])
    ck,dat=dff_cost(sim.dff,toggles[sim.ffd].mean()/n,.03,5.)
    regs=passed*(ck+sim.ckcap*v2)+len(sim.ffd)*n*dat+overhead
    active=rises=falls=0
    for bank,events in enumerate(zip(*sim.ram_events[start:end])):
        prev=sim.ram_events[start-1][bank][0] if start else 0
        for ce,we in events:
            active+=ce
            rises+=int(prev<ce)
            falls+=int(prev>ce)
            prev=ce
    pins=[b for r in sim.rom for p in ('ce_in','we_in','addr_in','wd_in') for b in r[p]]
    _,_,cap,fj,_=sim.ram
    ram=(active*(cell['ram_clock_fj']+cell['gck_fj'])+n*len(sim.rom)*cell['ck_fj']+
         rises*cell['e_rise_fj']+falls*cell['e_fall_fj']+toggles[pins].mean()*len(sim.rom)*(fj+.5*cap*v2))
    logic=float(toggles@sim.out_energy)+float(toggles@sim.cap)*.5*v2
    return dict(start=start,end=end,cycles=n,dff_pulses=passed,ram_pulses=active,
                logic_pj=logic/n/1000,register_pj=regs/n/1000,ram_pj=ram/n/1000,
                dynamic_pj=(logic+regs+ram)/n/1000)


def run(case):
    cell,=[r for r in characterize() if r['slew_ps']==30 and r['incremental_wire_ff']==0]
    sim=Simulator('icg_'+case)
    refs=[r for r in read(OUT/(TABLE[case]+'.csv')) if r['tokens']=='8']
    rows=[]
    for ref in refs:
        src=ref['source']
        power,=[r for r in read(STUDY/f'icg_{case}_power.csv') if
                r['source']==src and r['slew_ps']=='30' and r['incremental_wire_ff']=='0']
        cuts={t for window in INTERVALS[case].values() for t in window}
        sim.replay(src,ref,case,boundaries=cuts)
        assert set(sim.windows)==cuts
        for label,(start,end) in INTERVALS[case].items():
            r=price(sim,cell,start,end)
            if label=='whole':
                assert math.isclose(float(power['dynamic_mw']),r['dynamic_pj']*FREQ/1000,rel_tol=1e-9)
                assert int(power['reads'])+int(power['writes'])==r['ram_pulses']
                assert r['dff_pulses']==int(power['dffs'])*end-int(power['blocked_dff_pulses'])
            print(case,src,label,round(r['dynamic_pj'],2),r['ram_pulses'],flush=True)
            rows.append(dict(design=case,source=src,phase=label,**r))
    save(STUDY/f'phase_{case}.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='+',choices=INTERVALS)
    for name in p.parse_args().cases:
        run(name)
