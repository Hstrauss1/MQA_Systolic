"""Map, clock-gate and replay a single matched comparison on a native CI runner."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from map_arrays import ROOT, OUT, run
from gate_sram import insert, run as gates
from gate_sram_power import characterize, project
from equal_power import save
from activity_net import translate

HERE=Path(__file__).resolve().parent
MAP_CASES=('cluster','overlap','dual','fused','dual_fused','compact','dual16','compact_swap','compact_direct','h4_direct','h4_dual')
WASM='861c8e43c8732a30a0dcfa356ebdc9a7fff90e82b01fc937995597dd372da95f'


def read(file):
    with (OUT/file).open() as f:
        return list(csv.DictReader(f))


def map_one(name,prefix):
    if prefix:
        f=prefix/'synth/yowasp_yosys/yosys.wasm'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==WASM
    run(name,prefix)
    meta=json.loads((OUT/f'{name}_map.json').read_text())
    _,digest=insert(name,meta)
    print('Mapped and gated',name,digest,flush=True)


def analyze(name,prefix,lib=None,reuse=False):
    import gate_sram
    meta=json.loads((OUT/f'{name}_map.json').read_text())
    if not reuse:
        translate(name,prefix)
        subprocess.run([sys.executable,'-B',str(HERE/'replay_net.py'),name],cwd=ROOT,check=True)
    # Control transitive fanin replay checks each bank's CE/WE, separately
    # from the numerical replay of the entire mapped block.
    gate_sram.CASES=(name,)
    gates(lib,stem=name+'_gated')
    events=read(name+'_gated_banks.csv')
    measured=read(name+'_activity.csv')
    assert sorted(r['source'] for r in measured)==['baseline','reuse']
    results=[]
    for r in measured:
        group=[x for x in events if x['source']==r['source']]
        assert group and len(group)==meta['macros']
        for c in characterize():
            data=project(r,group,meta,c)
            data['gated_netlist']=group[0]['gated_sha256']
            results.append(data)
    save(OUT/(name+'_gated_power.csv'),results)
    nominal=sorted((r for r in results if r['slew_ps']==30 and r['incremental_wire_ff']==0),
                   key=lambda r:r['source'])
    assert len(nominal)==2
    a,b=nominal
    assert a['cycles']==b['cycles'] and a['reads']==b['reads'] and a['writes']==b['writes']
    tag='_'.join(str(x) for x in (a['gated_netlist'],round(a['gated_area_um2'],3),
                 a['cycles'],a['gates'],a['reads'],a['writes'],round(a['leakage_w']*1e9),
                 round(a['total_w']*1e9),round(b['total_w']*1e9),
                 round(a['original_w']*1e9),round(b['original_w']*1e9)))
    print('Replay result',tag)
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('energy='+tag,file=f)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('map','replay','reuse'))
    cli.add_argument('name',choices=MAP_CASES)
    cli.add_argument('--portable',type=Path)
    cli.add_argument('--windows-library',type=Path)
    a=cli.parse_args()
    if a.mode=='map':
        map_one(a.name,a.portable)
    else:
        analyze(a.name,a.portable,a.windows_library,a.mode=='reuse')
