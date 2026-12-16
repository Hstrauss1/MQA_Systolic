"""Re-evaluate mapped logic with one explicit buffer per overloaded driver."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

from liberty_paths import analyze, groups, library, read_top, attr
from map_cells import OUT, LIB, TARGETS

BUFFERS = ('BUF_X2','BUF_X4','BUF_X8','BUF_X16','BUF_X32')


def insert_buffers(top, lib, load):
    cells = top['cells']
    caps = defaultdict(float)
    drivers = {}
    for p in top['ports'].values():
        if p['direction']=='output':
            for bit in p['bits']:
                caps[bit] += load
    for instance, c in cells.items():
        if c['type']=='$scopeinfo':
            continue
        inputs, outputs, _ = lib[c['type']]
        for pin, cap in inputs.items():
            caps[c['connections'][pin][0]] += cap
        for pin,(limit,_) in outputs.items():
            if c['connections'].get(pin):
                bit = c['connections'][pin][0]
                drivers[bit] = instance,pin,limit
    fresh = 1+max(b for n in top['netnames'].values() for b in n['bits'] if isinstance(b,int))
    assert fresh > max(drivers)
    changes = []
    for bit,(inst,pin,limit) in drivers.items():
        if caps[bit]<=limit:
            continue
        # Leave every old sink and port on its original net. Break the
        # driver's connection with one non-inverting buffer on a private net.
        label = f'cap_buffer_{bit}'
        cell = next((b for b in BUFFERS if lib[b][0]['A']<=limit
                     and caps[bit]<=lib[b][1]['Z'][0]), None)
        if not cell:
            raise ValueError(f'No single buffer legal on net {bit} driving {caps[bit]} fF')
        assert label not in cells
        cells[inst]['connections'][pin]=[fresh]
        cells[label] = dict(type=cell,hide_name=0,parameters={},attributes={},
                            port_directions={'A':'input','Z':'output'},
                            connections={'A':[fresh],'Z':[bit]})
        top['netnames'][label+'_in'] = dict(hide_name=0,bits=[fresh],attributes={})
        changes.append(dict(bit=bit,driver=inst,cap_ff=caps[bit],limit_ff=limit,buffer=cell))
        fresh += 1
    return changes


def evaluate(mode, areas, directory=OUT):
    src = directory/f'{mode}.json'
    name,top = read_top(src)
    required = {c['type'] for c in top['cells'].values()}-{'$scopeinfo'}
    lib = library(LIB, required|set(BUFFERS))
    raw = analyze(LIB,src)
    area = sum(areas[c['type']] for c in top['cells'].values() if c['type']!='$scopeinfo')
    yosys = float(re.findall(r'Chip area for module .*?:\s*([0-9.]+)',
                             (directory/f'{mode}.log').read_text())[-1])
    assert abs(area-yosys)<1e-4
    changes = insert_buffers(top,lib,5.0)
    assert len(changes)==raw['counts']['max_cap_exceeded']
    dst = directory/f'{mode}_buffered.json'
    dst.write_text(json.dumps({'modules':{name:top}}))
    fixed = analyze(LIB,dst)
    assert not fixed['counts']['max_cap_exceeded']
    report = dict(raw=raw,changes=changes,buffered=fixed)
    (directory/f'{mode}_timing.json').write_text(json.dumps(report,indent=2))
    path = fixed['paths']['register_to_register']
    ns = path['delay_ns']
    return dict(design=mode,raw_area_um2=round(area,3),buffers=len(changes),
                cells=fixed['cells'],registers=fixed['registers'],
                area_um2=round(area+sum(areas[c['buffer']] for c in changes),3),
                raw_ns=raw['paths']['register_to_register']['delay_ns'],
                period_ns=ns,reciprocal_mhz=1000/ns,logic_depth=path['gates'],
                over_cap=fixed['counts']['max_cap_exceeded'],path_clips=path['clipped_stages'])


if __name__=='__main__':
    areas = {name:float(attr(detail,'area','0')) for name,detail in
             groups(LIB.read_text(encoding='utf8'),'cell')}
    rows = [evaluate(m,areas) for m in TARGETS]
    with (OUT/'estimates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)
