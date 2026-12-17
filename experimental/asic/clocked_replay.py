"""Replay Yosys integrated clock gates and bound their replication costs."""
import csv
import json
import math
from pathlib import Path

from clocked_tiles import digest, STUDY, OUT, CASES
from replay_net import Simulator
from gate_sram_power import characterize, project, FREQ


def read(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))


def save(file, rows):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def replay(case):
    name='icg_'+case
    meta=json.loads((OUT/(name+'_map.json')).read_text())
    assert meta['graph_sha256']==digest(OUT/(name+'_gates.json'))
    sim=Simulator(name)
    assert len(sim.enable)==meta['counts']['CLKGATE_X1']
    assert sum(sim.fanout.values())==meta['counts']['DFF_X1']==len(sim.ffd)
    # The VCD, cycle count and ordered state digest are from the original
    # command. 'direct' and 'paired' have identical external transactions.
    trace='paired' if case=='direct' else case
    path={'rolling2':'rtl_many','paired2':'rtl_many','cached':'rtl',
          'rolling':'rtl_pair','paired':'rtl_pair'}.get(trace,trace+'_reference')
    refs=[r for r in read(OUT/(path+'.csv')) if int(r['tokens'])==8]
    assert {r['source'] for r in refs}=={'baseline','reuse'} and len(refs)==2
    expected=read(STUDY/(case+'_activity.csv') if case in ('lean4','stripe4') else OUT/(case+'_activity.csv'))
    rows=[]
    details=[]
    models=characterize()
    for ref in refs:
        src=ref['source']
        a=sim.replay(src,ref,trace)
        a['design']=name
        old,=[r for r in expected if r['source']==src]
        for field in ('cycles','output_sha256','ram_reads','ram_writes'):
            assert str(a[field])==old[field],(field,a[field],old[field])
        n=a['cycles']
        assert n==len(sim.ram_events)
        banks=[]
        for i,events in enumerate(zip(*sim.ram_events)):
            ce=[0]+[v for v,_ in events]
            banks.append(dict(bank=i,sampled_cycles=n,
                reads=sum(c*(1-w) for c,w in events),writes=sum(c*w for c,w in events),
                ce_rises=sum(x<y for x,y in zip(ce,ce[1:])),ce_falls=sum(x>y for x,y in zip(ce,ce[1:]))))
        gated=sum(sim.fanout[c] for c in sim.enable)
        passed=sum(sim.fanout[c]*sim.clock_events[c] for c in sim.enable)
        blocked=gated*n-passed
        # Keep original data-pin activity, even on suppressed clock edges.
        # GCK drives <=24 clock pins per replicated gate. Charge the full
        # 25 fF table load for gate internals and add the chosen wire load.
        assert 24*sim.ckcap<=25
        replicas={c:math.ceil(sim.fanout[c]/24) for c in sim.enable}
        copies=sum(replicas.values())
        edges=sum(replicas[c]*sim.clock_events[c] for c in sim.enable)
        toggles=sum(replicas[c]*sim.gate_toggles[c] for c in sim.enable)
        extras=sum((replicas[c]-1)*sim.gate_toggles[c] for c in sim.enable)
        for c,enable in sim.enable.items():
            details.append(dict(design=name,source=src,clock=c,enable=enable,flops=sim.fanout[c],
                            replicas=replicas[c],pulses=sim.clock_events[c],enable_toggles=sim.gate_toggles[c]))
        for cell in models:
            r=project(a,banks,meta,cell)
            # E load for the original gates is already in the pin replay.
            # Use the larger of rising and falling internal energy for each edge.
            overhead=(copies*cell['ck_fj']+edges/n*cell['gck_fj']+
                toggles/n*max(cell['E_rise'],cell['E_fall'])+
                extras/n*.5*sim.voltage**2*cell['ecap_ff'])
            save_fj=a['clock_fj_cycle']*blocked/(n*len(sim.ffd))
            dyn=1000*r['dynamic_w']+(overhead-save_fj)*FREQ*1e-6
            leak=1000*r['leakage_w']+(copies-len(replicas))*cell['leakage_nw']*1e-6
            area=r['gated_area_um2']+(copies-len(replicas))*cell['area_um2']
            f=FREQ*min(1.,(15-leak)/dyn)
            assert 0<f<=FREQ and 0<blocked<n*len(sim.ffd)
            rows.append(dict(design=name,source=src,slew_ps=cell['slew_ps'],
                incremental_wire_ff=cell['incremental_wire_ff'],cycles=n,output_sha256=a['output_sha256'],
                area_um2=area,macros=meta['macros'],reads=a['ram_reads'],writes=a['ram_writes'],
                dffs=len(sim.ffd),gated_dffs=gated,logical_icgs=len(replicas),replicated_icgs=copies,
                blocked_dff_pulses=blocked,avoided_nj=save_fj*n*1e-6,icg_nj=overhead*n*1e-6,
                dynamic_mw=dyn,leak_mw=leak,nominal_mw=dyn+leak,mhz_at_15=f,
                jobs_per_us=f/n,nominal_nj=(dyn+leak)*n/FREQ,nj_at_15=(leak+dyn*f/FREQ)*n/f))
            if cell['slew_ps']==30 and cell['incremental_wire_ff']==0:
                print(rows[-1],flush=True)
    save(STUDY/(name+'_power.csv'),rows)
    save(STUDY/(name+'_groups.csv'),details)
