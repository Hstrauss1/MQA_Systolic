"""Reconcile mapped cost, test coverage and fixed-area linked budgets."""
from collections import Counter
import csv
import json
import math

from liberty_paths import read_top
from sram_cost import NAME, OUT, save


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    cases=[]
    linked=OUT.parent/'linked'
    broadcast={d['design']:float(d['added_um2']) for d in read(linked/'broadcast.csv')}
    costs={int(r['lanes']):r for r in read(OUT/'cost.csv')}
    for row in read(OUT/'area.csv'):
        w=int(row['width'])
        n=int(row['macro_count'])
        checks=read(OUT/f'l{w}_checks.csv')
        assert len(checks)==16
        for r in checks:
            assert int(r['reads'])==int(r['writes'])==96*4*int(r['slots'])
            assert int(r['macro_count'])==4*n
        assert {int(r['words_per_head']) for r in checks}=={1,2,w,2*w}
        assert {int(r['stalls']) for r in checks}=={0,1}
        print(w,'cases',len(checks),'head-states',sum(int(r['head_states']) for r in checks),
              'max error',max(float(r['max_abs_normalized']) for r in checks))
        name,top=read_top(OUT/f's{w}_buffered.json')
        types=Counter(c['type'] for c in top['cells'].values() if c['type']!='$scopeinfo')
        assert name=='linked_pe' and types.pop(NAME)==n
        assert sum(types.values())==int(row['stdcells'])
        assert types['DFF_X1']==int(row['registers'])
        assert not any(k.startswith('$') for k in types)
        assert math.isclose(float(row['sram_um2']),float(costs[w]['macro_area_um2']))
        assert math.isclose(float(row['logic_um2'])+float(row['sram_um2']),float(row['area_um2']))
        timing=json.loads((OUT/f's{w}_timing.json').read_text())
        assert timing['coverage']['ram_to_reg']>0 and timing['coverage']['reg_to_ram']>0
        assert not timing['counters'].get('clipped_lookups',0)
        assert float(row['max_path_ns'])<5
        edge=float(read(linked/f'edge{w}_estimate.csv')[0]['area_um2'])
        kv=float(read(linked/f'kv{w}_estimate.csv')[0]['area_um2'])
        shared=kv+broadcast[f'link{w}']
        for cap in (340,580,1058):
            first=32*edge+shared
            more=32*float(row['area_um2'])+shared
            columns=1+int((cap*1e6-first)//more)
            used=first+(columns-1)*more
            assert used<=cap*1e6<used+more
            cases.append(dict(lanes=w,cap_mm2=cap,heads=32,columns=columns,
                              macro_count=n*(columns-1)*32,used_mm2=round(used/1e6,9),
                              full_port_interval=int(costs[w]['cycles'])))
    save('budgets.csv',cases)


if __name__=='__main__':
    main()
