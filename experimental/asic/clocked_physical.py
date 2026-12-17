"""Export the exact ICG fanout assumed in clocked_replay and verify every pin."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from native_inputs import DEST, ROOT, OUT
from wave_physical import design_id, digest, emit

PAGED=('paged_wave','expanded_cache','paged_overlap')
CASES=('lean4','rolling2','cached','paired2','rolling')+PAGED
GATE='CLKGATE_X1'
RAM='fakeram45_32x64'


def replicate(d):
    cells=d['cells']
    clk,=d['ports']['clk']['bits']
    gates={c['connections']['GCK'][0]:c['connections'] for c in cells.values() if c['type']==GATE}
    assert all(p['CK']==[clk] for p in gates.values())
    fanout=defaultdict(list)
    banks=[]
    free=1+max(b for c in cells.values() for bits in c['connections'].values() for b in bits)
    for name,c in sorted(cells.items()):
        if c['type']=='DFF_X1':
            ck,=c['connections']['CK']
            if ck!=clk:
                fanout[ck].append(name)
        if c['type']==RAM:
            banks.append(name)
    assert set(fanout)==set(gates)
    def add(enable):
        nonlocal free
        instance=f'mqa_clock_{free}'
        assert instance not in cells
        cells[instance]=dict(type=GATE,parameters={},connections={'CK':[clk],'E':enable,'GCK':[free]})
        free+=1
        return [free-1]
    for ck,drivers in sorted(fanout.items()):
        for offset in range(24,len(drivers),24):
            net=add(gates[ck]['E'])
            for name in drivers[offset:offset+24]:
                cells[name]['connections']['CK']=net
    for name in banks:
        p=cells[name]['connections']
        assert p['clk']==[clk]
        p['clk']=add(p['ce_in'])


def check_graph(d):
    """Check the reimported clocks, including every CE and the actual fanout."""
    cells=d['cells']
    clk,=d['ports']['clk']['bits']
    gates={c['connections']['GCK'][0]:c['connections'] for c in cells.values() if c['type']==GATE}
    assert all(p['CK']==[clk] for p in gates.values())
    clocks=Counter()
    banks=set()
    masks=set()
    low=set()
    for c in cells.values():
        p=c['connections']
        if c['type']=='DFF_X1':
            clocks[p['CK'][0]]+=1
        elif c['type']==RAM:
            ck,=p['clk']
            assert ck not in banks and gates[ck]['E']==p['ce_in']
            banks.add(ck)
            assert len(p['w_mask_in'])==64
            masks.update(p['w_mask_in'])
        elif c['type']=='LOGIC0_X1':
            low.add(p['Z'][0])
    direct=clocks.pop(clk,0)
    assert not banks.intersection(clocks) and set(clocks)|banks==set(gates)
    assert 1<=min(clocks.values())<=max(clocks.values())<=24
    assert len(masks)==64*len(banks)
    assert masks=={c['connections']['Z'][0] for c in cells.values() if c['type']=='LOGIC1_X1'}
    assert low<={b for p in ('q_index','out_index') if p in d['ports'] for b in d['ports'][p]['bits']}
    uses=Counter(b for c in cells.values() for bits in c['connections'].values() for b in bits)
    assert all(uses[b]==2 for b in masks)
    assert all(uses[b]==2 for b in banks)
    assert all(uses[b]==n+1 for b,n in clocks.items())
    return dict(direct_clock_dffs=direct,replicated_icgs=len(clocks),gated_dffs=sum(clocks.values()),
                max_fanout=max(clocks.values()),macros=len(banks),mask_bit_ties=len(masks),output_ties=len(low))


def export(case,portable):
    name='cg_'+case
    src='icg_'+case
    meta=json.loads((OUT/f'{src}_map.json').read_bytes())
    top=meta['top']
    path=OUT/f'{src}_gates.json'
    assert digest(path)==meta['graph_sha256']
    d=json.loads(path.read_bytes())['modules'][meta['graph_top']]
    for k,c in list(d['cells'].items()):
        if c['type']=='$scopeinfo':
            assert not c['connections']
            del d['cells'][k]
    initial=design_id(d)
    replicate(d)
    summary=check_graph(d)
    if case not in PAGED:
        with (OUT.parent/f'stationary/{src}_power.csv').open() as f:
            power=list(csv.DictReader(f))
        assert len(power)==18
        for field in ('replicated_icgs','macros','gated_dffs'):
            assert {int(r[field]) for r in power}=={summary[field]}
    assert summary['direct_clock_dffs']+summary['gated_dffs']==meta['counts']['DFF_X1']
    modified=design_id(d)
    net=OUT/f'{name}.v'
    emit(d,net,top)
    del d
    tool=['node','experimental/rtl/portable_tool.cjs',str(portable.resolve()),'yosys'] if portable else ['yosys']
    script=('read_liberty -lib -ignore_miss_func results/asic/platform/lib/NangateOpenCellLibrary_typical.lib; '
            f'read_verilog experimental/rtl/sram_blackbox.v results/asic/{name}.v; '
            f'hierarchy -check -top {top}; check -assert; write_json results/asic/{name}-pins.json')
    subprocess.run(tool+['-q','-p',script],cwd=ROOT,check=True)
    imported=json.loads((OUT/f'{name}-pins.json').read_bytes())['modules'][top]
    assert check_graph(imported)==summary
    key=design_id(imported)
    assert modified==key,(modified,key)
    data=net.read_bytes()
    assert b':\\Users\\' not in data and b'/Users/' not in data
    info=dict(name=name,top=top,sha256=hashlib.sha256(data).hexdigest(),source_sha256=meta['netlist'],
              original_graph=initial,replicated_graph=modified,reimported_graph=key,**summary)
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/f'{name}.json').write_text(json.dumps(info,indent=2)+'\n',newline='\n')
    (DEST/f'{name}.v.gz').write_bytes(gzip.compress(data,compresslevel=6,mtime=0))
    print('Verified',name,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='+',choices=CASES)
    p.add_argument('--portable',type=Path)
    args=p.parse_args()
    for case in args.cases:
        export(case,args.portable)
