"""Stitch one mapped head to a KV store and price its 31 replica loads."""
from collections import defaultdict
import csv
import json

from liberty_paths import analyze, attr, groups, library, read_top
from map_linked import LIB, OUT


def stitch(name,w,heads=32):
    _,pe=read_top(OUT/f'{name}{w}_buffered.json')
    _,kv=read_top(OUT/f'kv{w}_buffered.json')
    types={c['type'] for m in (pe,kv) for c in m['cells'].values()}-{'$scopeinfo'}
    buff='BUF_X8'
    lib=library(LIB,types|{buff,'BUF_X4'})
    unit_area=next(float(attr(body,'area')) for k,body in groups(LIB.read_text(encoding='utf8'),'cell')
                   if k==buff)
    ports=pe['ports']
    cells=pe['cells']
    fresh=max(bit for c in cells.values() for bits in c['connections'].values()
              for bit in bits if isinstance(bit,int))+1
    # Resolve the representative K/V input load from the actual mapped cells.
    caps=defaultdict(float)
    for cell in cells.values():
        if cell['type']=='$scopeinfo':
            continue
        for pin,cap in lib[cell['type']][0].items():
            caps[cell['connections'][pin][0]]+=cap
    old=kv['ports']
    aliases={old['clk']['bits'][0]:ports['clk']['bits'][0]}
    def remap(bit):
        nonlocal fresh
        if isinstance(bit,str):
            return bit
        if bit not in aliases:
            aliases[bit]=fresh
            fresh+=1
        return aliases[bit]
    extra={}
    for port in ('k_addr','v_addr'):
        aliases.update(zip(old[port]['bits'],ports.pop(port)['bits'],strict=True))
    for port in ('k','v'):
        for j,(src,dst) in enumerate(zip(old[port]['bits'],ports.pop(port)['bits'],strict=True)):
            assert caps[dst]>0
            extra[dst]=(heads-1)*caps[dst]
            cells[f'tree_{port}_{j}']=dict(type=buff,connections={'A':[remap(src)],'Z':[dst]})
    for label,spec in old.items():
        if label in ('k_addr','v_addr','k','v','clk'):
            continue
        assert spec['direction']=='input'
        ports['store_'+label]=dict(direction='input',bits=list(map(remap,spec['bits'])))
    for label,c in kv['cells'].items():
        if c['type']!='$scopeinfo':
            cells['kv_'+label]=dict(type=c['type'],connections={
                pin:list(map(remap,bits)) for pin,bits in c['connections'].items()})
    assert len(extra)==32*w
    result=analyze(LIB,None,netlist=(f'{name}{w}_kv',pe),extra_loads=extra)
    (OUT/f'{name}{w}_broadcast.json').write_text(json.dumps(result,indent=2))
    x4_limit=lib['BUF_X4'][1]['Z'][0]
    row=dict(design=name+str(w),heads=heads,broadcast_cell=buff,buffers=len(extra),
             added_um2=len(extra)*unit_area,peak_load_ff=max(extra.values())*heads/(heads-1),
             x4_over_cap=sum(ff*heads/(heads-1)>x4_limit for ff in extra.values()),
             over_cap=result['counts']['max_cap_exceeded'],clipped=result['counts']['clipped_lookups'])
    for kind,path in result['paths'].items():
        row[kind]=path['delay_ns'] if path else 0
    print(row,flush=True)
    return row


if __name__=='__main__':
    results=[stitch(k,w) for w in (4,8) for k in ('link','edge')]
    with (OUT/'broadcast.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
