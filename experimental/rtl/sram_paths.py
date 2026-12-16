"""Pre-layout propagation with clocked 1RW macro launch and capture pins."""
from collections import Counter, defaultdict
import argparse
import csv
from graphlib import TopologicalSorter
import json
import re

from estimate_cells import insert_buffers, BUFFERS, LIB
from liberty_paths import Arrival, attr, groups, interpolate, library, numbers, read_top
from sram_cost import NAME, OUT, validate, views, save


def buffered(top, macros, lib, params):
    # The macro's data/control pins all present 5 fF. Temporarily model them
    # as 5 fF external output loads for the existing single-buffer pass.
    assert params['signal_ff']==5.
    pins=[b for cell in macros.values() for pin,bits in cell['connections'].items()
          if pin not in ('clk','rd_out') for b in bits if isinstance(b,int)]
    graph=dict(top,ports=dict(top['ports'],macro_sinks=dict(direction='output',bits=pins)),
               cells={n:c for n,c in top['cells'].items() if n not in macros})
    changes=insert_buffers(graph,lib,5.)
    top['cells']={**graph['cells'], **macros}
    return changes


def delay(top,macros,lib,params,model):
    # Match liberty_paths.analyze's convention for stdcells. Keep memory as
    # its own launch/capture class so a RAM boundary cannot disappear in I/O.
    slew=0.030
    inputs,drivers,sinks,loads={}, {}, [], defaultdict(float)
    graph=TopologicalSorter()
    clock=top['ports']['clk']['bits'][0]
    stats=Counter()
    for name,port in top['ports'].items():
        for i,bit in enumerate(port['bits']):
            pin=f'{name}[{i}]'
            if port['direction']=='input':
                inputs[bit]={('input',d):Arrival(0.,slew,pin,0,0.,0) for d in (0,1)}
            else:
                loads[bit]+=5.
                sinks.append(('output',pin,bit,None))
    for name,c in top['cells'].items():
        kind=c['type']
        if name in macros or kind=='$scopeinfo':
            continue
        pins={pin:v[0] for pin,v in c['connections'].items() if v}
        inc,out,setup=lib[kind]
        for p,cap in inc.items():
            loads[pins[p]]+=cap
        if setup:
            assert pins['CK']==clock
            sinks.append(('reg',name+'.D',pins['D'],setup['D']))
        for pin,(limit,arcs) in out.items():
            if pin not in pins:
                continue
            b=pins[pin]
            assert b not in drivers
            drivers[b]=(name+'.'+pin,limit,arcs,bool(setup),pins)
            graph.add(b,*([] if setup else [pins[src] for src,_,_ in arcs]))
    pinlib=dict(groups(model,'bus'))
    output=pinlib['rd_out']
    limit=float(attr(output,'max_capacitance'))
    for name,c in macros.items():
        con=c['connections']
        assert con['clk']==[clock] and con['w_mask_in']==['1']*64
        for pin in ('wd_in','we_in','addr_in','ce_in'):
            for i,bit in enumerate(con[pin]):
                if isinstance(bit,int):
                    loads[bit]+=params['signal_ff']
                    sinks.append(('ram',f'{name}.{pin}[{i}]',bit,None))
        for i,bit in enumerate(con['rd_out']):
            assert bit not in inputs and bit not in drivers
            cap=loads[bit]
            assert 0<cap<=limit,cap
            source=inputs[bit]={}
            for d,key in enumerate(('rise_transition','fall_transition')):
                [(_,block)]=groups(output,key)
                a,b=numbers(block,'index_1')
                u,v=numbers(block,'values')
                if not a<=cap<=b:
                    stats['ram_slew_clamps']+=1
                out_slew=u+(min(b,max(a,cap))-a)/(b-a)*(v-u)
                cq=params['clk_q_ns']
                source['ram',d]=Arrival(cq,out_slew,f'{name}.rd_out[{i}]',0,cq,0)
    clock_launch={('reg',0):Arrival(0.,slew,'',0,0.,0)}
    for bit in graph.static_order():
        if bit in inputs or isinstance(bit,str):
            continue
        pin,limit,arcs,ff,pins=drivers[bit]
        best=inputs[bit]={}
        if bit not in loads:
            continue
        cap=loads[bit]
        assert cap<=limit,(pin,cap,limit)
        for src,sense,pair in arcs:
            feeding=clock_launch if ff else inputs.get(pins[src],{})
            for (origin,edge),prev in feeding.items():
                for d,(delay_lut,transition) in enumerate(pair):
                    if not ff and sense!='non_unate' and (edge^d)!=(sense=='negative_unate'):
                        continue
                    value,c1=interpolate(delay_lut,prev.slew,cap,stats)
                    total=prev.time+value
                    if (origin,d) in best and total<=best[origin,d].time:
                        continue
                    out_slew,c2=interpolate(transition,prev.slew,cap,stats)
                    best[origin,d]=Arrival(total,out_slew,pin if ff else prev.start,
                        0 if ff else prev.depth+1,value if ff else prev.clkq,prev.clipped+int(c1 or c2))
    paths={}
    coverage=Counter()
    for capture,pin,b,setup in sinks:
        if not isinstance(b,int):
            continue
        if not inputs.get(b):
            raise ValueError(f'Unreached {pin}')
        seen=set()
        for (origin,d),arrival in inputs[b].items():
            key=origin+'_to_'+capture
            seen.add(key)
            extra=params['setup_ns'] if capture=='ram' else 0.
            clipped=False
            if setup:
                extra,clipped=interpolate(setup[d],arrival.slew,slew,stats,True)
            total=arrival.time+extra
            if key not in paths or paths[key]['delay_ns']<total:
                paths[key]=dict(delay_ns=total,clock_q_ns=arrival.clkq,setup_ns=extra,
                    launch=arrival.start,endpoint=pin,logic_depth=arrival.depth,
                    lookup_clips=arrival.clipped+int(clipped))
        coverage.update(seen)
    assert {'ram_to_reg','reg_to_ram','reg_to_reg'}<=paths.keys()
    return dict(paths=paths,coverage=coverage,counters=stats)


def evaluate(w,areas,model,params):
    stem=f's{w}'
    name,top=read_top(OUT/f'{stem}.json')
    assert name=='linked_pe'
    macros={n:c for n,c in top['cells'].items() if c['type']==NAME}
    assert len(macros)==(3 if w==4 else 4)
    counts=Counter(c['type'] for c in top['cells'].values() if c['type'] not in (NAME,'$scopeinfo'))
    raw=sum(areas[k]*n for k,n in counts.items())
    log=(OUT/f'{stem}.log').read_text()
    found=re.findall(r'Chip area for module .*?:\s*([0-9.]+)',log)
    if found:
        assert abs(raw-float(found[-1]))<1e-4
    lib=library(LIB, set(counts)|set(BUFFERS))
    changes=buffered(top,macros,lib,params)
    cells=raw+sum(areas[change['buffer']] for change in changes)
    ram=len(macros)*params['area_um2']
    report=delay(top,macros,lib,params,model)
    report['buffers']=changes
    report['cell_counts_raw']=counts
    (OUT/f'{stem}_timing.json').write_text(json.dumps(report,indent=2))
    (OUT/f'{stem}_buffered.json').write_text(json.dumps({'modules':{name:top}}))
    with (OUT.parent/'linked'/f'link{w}_estimate.csv').open(newline='') as f:
        baseline=next(csv.DictReader(f))
    old=float(baseline['area_um2'])
    paths={k:r['delay_ns'] for k,r in report['paths'].items()}
    internal=max(t for k,t in paths.items() if 'input' not in k and 'output' not in k)
    return dict(width=w,stdcells=sum(counts.values())+len(changes),registers=sum(v for k,v in counts.items() if k.startswith('DFF_')),
                prior_registers=baseline['registers'],macro_count=len(macros),buffers=len(changes),logic_um2=round(cells,3),
                sram_um2=round(ram,3),area_um2=round(cells+ram,3),register_design_um2=old,
                area_saving_pct=100*(1-(cells+ram)/old),period_ns=internal,register_design_ns=float(baseline['period_ns']),
                max_path_ns=max(paths.values()),**paths)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--width',type=int,nargs='+',default=[4,8],choices=[4,8])
    args=cli.parse_args()
    areas={k:float(attr(b,'area','0')) for k,b in groups(LIB.read_text(encoding='utf8'),'cell')}
    model,lef=views(False)
    params=validate(model,lef)
    rows=[]
    for w in args.width:
        row=evaluate(w,areas,model,params)
        print(row,flush=True)
        save(f's{w}_estimate.csv',[row])
        rows.append(row)
    if set(args.width)=={4,8}:
        save('area.csv',rows)
