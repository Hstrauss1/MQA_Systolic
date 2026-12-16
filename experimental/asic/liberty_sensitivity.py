"""Independent uniform event-rate sensitivity. Never substitutes for OpenROAD data.

Counts every mapped instance and every signal sink capacitance. Characterizes
cell-internal energy at a common slew and load. This does not propagate activity.
"""
import argparse
from collections import Counter
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rtl'))
import power_pe
import power_internal_lib
from power_pe import read_power_lib
from power_internal_lib import read_arcs
from power_internal import register_events
from liberty_paths import attr,groups,numbers
from equal_power import BASE,SLACK,save
from check_flow import sha,check

RAM='fakeram45_32x64'
TIES=('LOGIC0_X1','LOGIC1_X1')
FLOP='DFF_X1'
FREQ=1000/6


def ram_costs():
    body=(BASE/f'platform/lib/{RAM}.lib').read_text()
    check(float(attr(body,'nom_voltage'))==1.1,'unexpected macro voltage')
    pins=dict(list(groups(body,'pin'))+list(groups(body,'bus')))
    def pin_cost(pin):
        # Both write-enable alternatives have the same tabulated energy.
        tables=[numbers(detail,'values')[0] for _,arc in groups(pins[pin],'internal_power')
                for edge in ('rise_power','fall_power') for _,detail in groups(arc,edge)]
        check(len(set(tables))==1,'unhandled SRAM polarity or enable condition')
        return float(attr(pins[pin],'capacitance')),tables[0]
    clk_cap,clk_fj=pin_cost('clk')
    terms=[(width,*pin_cost(name)) for name,width in
           [('we_in',1),('ce_in',1),('addr_in',5),('wd_in',64)]]
    data_cap=sum(width*cap for width,cap,_ in terms)
    data_fj=sum(width*fj for width,_,fj in terms)
    return clk_cap,2*clk_fj,data_cap,data_fj,float(attr(body,'cell_leakage_power'))


def load(name,lib):
    record=json.loads((BASE/(name+'_map.json')).read_text())
    file=BASE/(name+'.v')
    check(sha(file)==record['netlist'],'stale mapped netlist')
    data=file.read_text(encoding='utf8')
    counts=Counter(re.findall(r'(?m)^  (\w+) \S+\s+\(',data))
    check(counts[RAM]==record['macros'],'macro count')
    check(counts[FLOP]==data.count('.CK(clk)')>0,'all flops directly clocked')
    check(counts[RAM]==data.count('.clk(clk)'),'RAM clocks')
    ties={n:k for k,n in re.findall(r'(?m)^  LOGIC([01])_X1 \S+\s*\(\s*\.Z\(([^)]+)\)\s*\);',data)}
    check(len(ties)==sum(counts[t] for t in TIES),'unrecognized tie')
    masks=re.findall(r'\.w_mask_in\(\{([^}]+)\}\)',data)
    check(len(masks)==counts[RAM] and all(
        len(mask.split(','))==64 and all(ties[n.strip()]=='1' for n in mask.split(','))
        for mask in masks),'expected full write masks')
    ports=re.findall(r'(?m)^  output (?:\[(\d+):0\] )?(\w+);',data)
    output_bits=sum(1+int(msb or 0) for msb,_ in ports)
    names={name for _,name in ports}
    static_outputs=sum(n.split('[')[0] in names for n in ties)
    cap=0.
    leak=0.
    for kind,count in counts.items():
        if kind==RAM or kind in TIES:
            continue
        leakage,pins,_=lib[kind]
        check(math.isfinite(leakage),'missing leakage '+kind)
        leak+=count*leakage
        cap+=count*sum(c for pin,c in pins.items() if pin!='CK')
    # Directly reset-driven input pins are static. Ignore downstream
    # correlations, as for every other input signal in this sensitivity.
    for kind,con in re.findall(r'(?ms)^  (\w+) \S+\s+\((.*?)\);',data):
        for pin in re.findall(r'\.(\w+)\(reset\)',con):
            cap-=lib[kind][1][pin]
    cap+=5*(output_bits-static_outputs)
    logfile=BASE/(name+'-power.log')
    if not logfile.exists():
        logfile=BASE/(name+'-power-direct.log')
    setup=hold=None
    if logfile.exists():
        log=logfile.read_text(encoding='utf8',errors='replace')
        if 'ASIC_EARLY_POWER unplaced_no_wire' in log or f'ASIC_STAGE {name} load' in log:
            check(f"ASIC_START {name} {record['top']} " in log,'mismatched timing log')
            check(f"ASIC_INSTANCES {sum(counts.values())} BANKS {counts[RAM]}" in log,
                  'wrong instance count in log')
            section=log.split('ASIC_EARLY_TIMING unplaced_no_wire',1)[1].split('ASIC_',1)[0]
            setup,hold=[float(m[1]) for s in section.splitlines() if (m:=SLACK.match(s.strip()))]
            check(setup<6,'setup exceeds reference period')
    return dict(counts=counts,cap=cap,leak=leak,setup=setup,hold=hold,area=record['area_um2'])


def coefficients(arcs,slew,load):
    energy={}
    for kind,entries in arcs.items():
        if kind==FLOP:
            continue
        # Each settled output transition pays one table value. Average
        # both polarities and all available related-pin/condition arcs.
        values=[float(t.at(slew,load)[0]) for arc in entries for t in arc.tables]
        energy[kind]=sum(values)/len(values)
    return energy


def dff_cost(arcs,activity,slew,load):
    # Independent symmetric flips with probability activity in each cycle.
    clock=data=probability=0.
    for old,d,nex in product((0,1),repeat=3):
        p=0.5*(activity if old!=d else 1-activity)*(activity if d!=nex else 1-activity)
        probability+=p
        for pin,i,direction in register_events(arcs,old,d,nex,True):
            fj=float(arcs[i].tables[direction].at(slew,load if pin in ('Q','QN') else 0.)[0])
            if pin=='CK': clock+=p*fj
            else: data+=p*fj
    check(abs(probability-1)<1e-12,'non-normalized DFF probabilities')
    return clock,data


def estimate(name,design,voltage,lib,ram,arcs,logic,activity,slew,load):
    cells=design['counts']
    banks,flops=cells[RAM],cells[FLOP]
    clkcap,clkfj,datacap,datafj,ram_leak=ram
    ck,d=dff_cost(arcs[FLOP],activity,slew,load)
    components=dict(
        logic_internal=activity*sum(cells[k]*e for k,e in logic.items()),
        dff_internal=d*flops,
        dff_clock=flops*(ck+lib[FLOP][1]['CK']*voltage**2),
        pin_charge=0.5*activity*design['cap']*voltage**2,
        ram_clock=banks*(clkfj+clkcap*voltage**2),
        ram_data=banks*activity*(datafj+0.5*datacap*voltage**2))
    watts={key+'_w':fj*FREQ*1e-9 for key,fj in components.items()}
    dyn=sum(watts.values())
    leak=(design['leak']+ram_leak*banks)*1e-9
    return dict(design=name,activity=activity,characterization_ps=slew*1000,
                characterization_ff=load,area_um2=design['area'],macros=banks,dffs=flops,
                reference_mhz=FREQ,voltage_v=voltage,**watts,logic_leakage_w=design['leak']*1e-9,
                ram_leakage_w=banks*ram_leak*1e-9,dynamic_w=dyn,leakage_w=leak,total_w=dyn+leak,
                setup_slack_ns=design['setup'],hold_slack_ns=design['hold'],
                setup_mhz=1000/(6-design['setup']) if design['setup'] is not None else None,
                hold_ok=int(design['hold']>=0) if design['hold'] is not None else None)


def run(extra=()):
    # Resolve both imported readers against the very same platform as the mapping.
    power_pe.LIB=power_internal_lib.LIB=BASE/'platform/lib/NangateOpenCellLibrary_typical.lib'
    voltage,lib=read_power_lib()
    primary=('linked','cached')
    inputs={name:load(name,lib) for name in (*primary,*extra)}
    comparisons={primary:[]}
    if 'banked' in inputs:
        comparisons[('linked','banked')]=[]
        comparisons[('banked','cached')]=[]
    if 'rolling' in inputs and 'paired' in inputs:
        comparisons[('rolling','paired')]=[]
    ram=ram_costs()
    arcs=read_arcs(set().union(*(d['counts'] for d in inputs.values()))-set(TIES)-{RAM})
    raw=[]
    for slew,load_ff in ((0.030,5.),(0.015,5.),(0.060,5.),(0.030,2.),(0.030,10.)):
        logic=coefficients(arcs,slew,load_ff)
        for activity in (.05,.10,.20):
            model={n:estimate(n,d,voltage,lib,ram,arcs,logic,activity,slew,load_ff)
                   for n,d in inputs.items()}
            raw.extend(model.values())
            for pair,rows in comparisons.items():
                budget=min(model[n]['total_w'] for n in pair)
                for n in pair:
                    row=model[n].copy()
                    power_limit=FREQ*max(0,budget-row['leakage_w'])/row['dynamic_w']
                    setup=row['setup_mhz']
                    usable=min(power_limit,setup) if setup is not None else None
                    # Continuous matched-area replication, ignoring integer tiling.
                    ref=pair[0]
                    copies=model[ref]['area_um2']/row['area_um2']
                    density_limit=FREQ*max(0,budget/copies-row['leakage_w'])/row['dynamic_w']
                    row.update(budget_w=budget,power_mhz=power_limit,model_mhz=usable,
                               hold_gated_mhz=usable if row['hold_ok'] else '',
                               **{f'copies_in_{ref}_area':copies,
                                  f'watts_for_{ref}_area_at_ref':copies*row['total_w']},
                               watts_for_one_at_setup=(row['leakage_w']+
                               row['dynamic_w']*setup/FREQ) if setup is not None else None,
                               mhz_at_matched_area_power=(min(setup,density_limit)
                                                         if setup is not None else None))
                    if pair!=primary:
                        row['power_mhz_at_matched_area']=density_limit
                    rows.append(row)
                    if (slew,load_ff)==(.03,5.):
                        print('/'.join(pair),n,activity,'W',row['total_w'],'power-only MHz',
                              power_limit,'timing-limited MHz',usable,'replicated W',
                              copies*row['total_w'])
    for pair,rows in comparisons.items():
        filename='liberty_sensitivity' if pair==primary else 'liberty_'+'_vs_'.join(pair)
        save(BASE/(filename+'.csv'),rows)
    if extra:
        save(BASE/'liberty_all.csv',raw)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--extra',nargs='+',choices=['banked','rolling','paired'],default=[],
                     help='Additional maps. Each matched comparison has its own power budget.')
    run(cli.parse_args().extra)
