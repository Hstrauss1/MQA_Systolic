"""Compare identically inserted SRAM clock gates under matched replay activity."""
from collections import Counter
import csv
import json
import math
from gate_sram import CASES,SOURCES,BASE,LIB,ICG,check,sha,save
from liberty_paths import attr,groups,table,interpolate
from liberty_sensitivity import ram_costs,FREQ
from power_internal_lib import PowerTable

V=1.1


def characterize():
    data=LIB.read_text()
    cell=next(body for kind,body in groups(data,'cell') if kind==ICG)
    check(attr(cell,'clock_gating_integrated_cell')=='latch_posedge','wrong gate polarity')
    pins=dict(groups(cell,'pin'))
    check(attr(pins['GCK'],'state_function')=='(CK & IQ)','unexpected clock function')
    ckcap,ckfj,_,_,_=ram_costs()
    check(ckcap<float(attr(pins['GCK'],'max_capacitance')),'excessive local gate load')
    results=[]
    for ps in (15,30,60):
        for wire in (0,10,25):
            load=ckcap+wire
            check(load<=float(attr(pins['GCK'],'max_capacitance')),'unsupported wire load')
            values={}
            for pin in ('CK','E','GCK'):
                for edge in ('rise','fall'):
                    samples=[]
                    for _,arc in groups(pins[pin],'internal_power'):
                        if pin=='GCK' and attr(arc,'when')!='E':
                            continue
                        if not list(groups(arc,edge+'_power')):
                            continue
                        lut=PowerTable.parse(arc,edge)
                        v,clamp_x,clamp_y=lut.at(ps/1000,load)
                        check(not clamp_x and not clamp_y,'outside power table')
                        samples.append(float(v))
                    # Conservative envelope over tabulated enable states.
                    values[pin+'_'+edge]=max(samples)
            timing=next(arc for _,arc in groups(pins['GCK'],'timing') if attr(arc,'when')=='E')
            timing_ps={}
            for k in ('cell_rise','cell_fall','rise_transition','fall_transition'):
                val,clipped=interpolate(table(timing,k,'Timing_7_7'),ps/1000,load,Counter())
                check(not clipped,'clock load or slew out of range')
                timing_ps[k+'_ps']=val*1000
            ckin=float(attr(pins['CK'],'capacitance'))
            ecap=float(attr(pins['E'],'capacitance'))
            results.append(dict(slew_ps=ps,incremental_wire_ff=wire,area_um2=float(attr(cell,'area')),
                leakage_nw=float(attr(cell,'cell_leakage_power')),ram_clock_fj=ckfj+ckcap*V**2,
                ckcap_ff=ckin,ecap_ff=ecap,output_load_ff=load,
                ck_fj=values['CK_rise']+values['CK_fall']+ckin*V**2,
                gck_fj=values['GCK_rise']+values['GCK_fall']+wire*V**2,
                e_rise_fj=values['E_rise']+.5*ecap*V**2,
                e_fall_fj=values['E_fall']+.5*ecap*V**2,**timing_ps,**values))
    return results


def read(path):
    with (BASE/path).open() as f:
        return list(csv.DictReader(f))


def project(row,banks,meta,cell):
    n=len(banks)
    cycles=int(row['cycles'])
    check(n==meta['macros'] and len({b['bank'] for b in banks})==n,'missing bank')
    check(all(cycles==int(b['sampled_cycles'])==int(row['sampled_cycles']) for b in banks),
          ('measurement window mismatch',row['design'],row['source']))
    reads,writes,rises,falls=[sum(int(b[k]) for b in banks)
                              for k in ('reads','writes','ce_rises','ce_falls')]
    delta=(int(row['ram_reads'])-reads,int(row['ram_writes'])-writes)
    check(delta==(0,0),'event count mismatch')
    active=reads+writes
    idle=n*cycles-active
    check(idle>=0 and math.isclose(n*cell['ram_clock_fj'],float(row['ram_clock_fj_cycle'])),
          'incorrect baseline clock charge')
    gate_fj=n*cell['ck_fj']+(active*cell['gck_fj']+rises*cell['e_rise_fj']+
                            falls*cell['e_fall_fj'])/cycles
    saved_fj=idle*cell['ram_clock_fj']/cycles
    dynamic=float(row['dynamic_w'])+(gate_fj-saved_fj)*FREQ*1e-9
    leakage=float(row['leakage_w'])+n*cell['leakage_nw']*1e-9
    check(dynamic>0,'inconsistent clock savings')
    return dict(design=row['design'],source=row['source'],cycles=cycles,sha256=row['output_sha256'],
                slew_ps=cell['slew_ps'],incremental_wire_ff=cell['incremental_wire_ff'],
                gates=n,reads=reads,writes=writes,ce_rises=rises,ce_falls=falls,
                excluded_replay_reads=delta[0],excluded_replay_writes=delta[1],
                clock_pulses=active,blocked_pulses=idle,idle_fraction=idle/(cycles*n),
                icg_fj_cycle=gate_fj,avoided_clock_fj_cycle=saved_fj,reference_mhz=FREQ,
                original_area_um2=meta['area_um2'],gated_area_um2=meta['area_um2']+n*cell['area_um2'],
                original_w=float(row['total_w']),dynamic_w=dynamic,leakage_w=leakage,total_w=dynamic+leakage,
                saving_fraction=1-(dynamic+leakage)/float(row['total_w']),
                original_nj=1000*float(row['total_w'])*cycles/FREQ,
                gated_nj=1000*(dynamic+leakage)*cycles/FREQ)


def pair(a,b):
    check(a['sha256']==b['sha256'],'design outputs disagree')
    cap=min(a['total_w'],b['total_w'])
    area=max(a['gated_area_um2'],b['gated_area_um2'])
    def mhz(r,copies=1.):
        return FREQ*max(0,cap/copies-r['leakage_w'])/r['dynamic_w']
    fa,fb=mhz(a),mhz(b)
    na,nb=area/a['gated_area_um2'],area/b['gated_area_um2']
    rate=a['cycles']/b['cycles']
    return dict(reference=a['design'],candidate=b['design'],source=a['source'],slew_ps=a['slew_ps'],
                incremental_wire_ff=a['incremental_wire_ff'],budget_w=cap,area_um2=area,
                reference_power_mhz=fa,candidate_power_mhz=fb,
                reference_copies=na,candidate_copies=nb,
                rate_fixed_clock=rate,rate_per_area_fixed_clock=rate*nb/na,
                rate_equal_power=rate*fb/fa,rate_equal_area_power=rate*nb*mhz(b,nb)/(na*mhz(a,na)),
                candidate_energy_over_reference=b['gated_nj']/a['gated_nj'])


def scaled(row,scale,internal_fj):
    """Change ONLY active SRAM internal clock energy. Pin charging stays fixed."""
    extra=internal_fj*(scale-1)*row['clock_pulses']
    delta=extra*FREQ*1e-9/row['cycles']
    return dict(row,dynamic_w=row['dynamic_w']+delta,total_w=row['total_w']+delta,
                gated_nj=row['gated_nj']+extra*1e-6)


def run():
    cells=characterize()
    save(BASE/'gated_characterization.csv',cells)
    events=read('gated_banks.csv')
    log=(BASE/'gated_icarus.log').read_text()
    pulses=sum(int(b['reads'])+int(b['writes']) for b in events)
    check(f' {pulses} pulses' in log and 'PASS final readback' in log,'missing simulation')
    rows={}
    for name in CASES:
        activity=read(name+'_activity.csv')
        meta=json.loads((BASE/(name+'_map.json')).read_text())
        orig=sha(BASE/(name+'.v'))
        gated=sha(BASE/('gated_'+name+'.v'))
        check(orig==meta['netlist'],'stale source map')
        for source in SOURCES:
            [row]=[r for r in activity if r['source']==source]
            banks=[r for r in events if r['design']==name and r['source']==source]
            check(all(b['orig_sha256']==orig and b['gated_sha256']==gated for b in banks),
                  'stale connectivity check')
            for i,c in enumerate(cells):
                rows[name,source,i]=project(row,banks,meta,c)
    comparisons=[]
    sweep=[]
    internal=ram_costs()[1]
    for ref,cand in [('linked','banked'),('linked','cached'),('banked','cached'),('rolling','paired'),
                     ('rolling2','linked'),('rolling2','banked'),('rolling2','paired2'),
                     ('rolling','direct'),('paired','direct')]:
        for source in SOURCES:
            for i in range(len(cells)):
                comparisons.append(pair(rows[ref,source,i],rows[cand,source,i]))
                if cells[i]['slew_ps']==30 and cells[i]['incremental_wire_ff']==0:
                    a,b=rows[ref,source,i],rows[cand,source,i]
                    diff=(b['clock_pulses']-a['clock_pulses'])*internal*1e-6
                    crossing=1-(b['gated_nj']-a['gated_nj'])/diff if diff else None
                    for scale in (0,.25,.50,.75,1.,1.5,2.):
                        comparison=pair(scaled(a,scale,internal),scaled(b,scale,internal))
                        sweep.append(dict(**comparison,active_internal_scale=scale,
                                          fixed_clock_energy_crossing_scale=crossing))
    save(BASE/'gated_power.csv',list(rows.values()))
    save(BASE/'gated_comparison.csv',comparisons)
    save(BASE/'gated_macro_sensitivity.csv',sweep)
    for r in rows.values():
        if r['slew_ps']==30 and r['incremental_wire_ff']==0:
            print(r['source'],r['design'],'idle',r['idle_fraction'],'gated mW',r['total_w']*1000,
                  'energy nJ',r['gated_nj'])
    for r in comparisons:
        if r['slew_ps']==30 and r['incremental_wire_ff']==0:
            print(r['source'],r['candidate'],'over',r['reference'],'power',r['rate_equal_power'],
                  'power and area',r['rate_equal_area_power'])


if __name__=='__main__':
    run()
