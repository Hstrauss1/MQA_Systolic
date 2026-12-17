"""Prepare only verified mapped inputs for the native implementation job."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/asic'
HERE=Path(__file__).resolve().parent
DEST=HERE/'netlists'
FEEDBACK=('carry0','carry2','paired2')
SPLIT=('score4','stripe4','lean4')
ROOM=tuple('core1050_'+case for case in ('cached',*SPLIT))
CG=('cg_lean4','cg_rolling2','cg_cached','cg_paired2','cg_rolling','cg_paged_wave','cg_expanded_cache','cg_paged_overlap')
CASES=('linked','rolling2','cached','banked','gated_direct','gated_rolling','gated_cluster','gated_dual','gated_overlap','gated_fused','gated_dual_fused','gated_compact','gated_dual16','gated_compact_swap','gated_compact_direct','gated_h4_direct','gated_h4_dual')+SPLIT+CG


def pack(name):
    if name in CG:
        raise ValueError("Use clocked_physical.py to export verified replicated clock gates")
    content=(OUT/(name+'.v')).read_bytes()
    digest=hashlib.sha256(content).hexdigest()
    base=name.removeprefix('gated_')
    meta=json.loads((OUT/(base+'_map.json')).read_text())
    if base==name:
        assert digest==meta['netlist']
        if name in SPLIT:
            with (OUT.parent/f'stationary/{name}_graph.csv').open() as f:
                [record]=csv.DictReader(f)
            assert record['mapped_graph']==record['reimported_graph']
            assert record['mapped_sha256']==digest
            content=(OUT/f'{name}-pins.v').read_bytes()
            digest=hashlib.sha256(content).hexdigest()
            assert digest==record['physical_sha256']
    else:
        with (OUT/'gated_banks.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['design']==base]
        assert len(rows)==meta['macros']*2
        assert all(r['gated_sha256']==digest and r['orig_sha256']==meta['netlist'] for r in rows)
        assert content.count(b'CLKGATE_X1 mqa_gate_icg')==meta['macros']
    assert len(re.findall(rb'(?m)^  fakeram45_32x64 ',content))==meta['macros']
    assert b':\\Users\\' not in content and b'/Users/' not in content
    DEST.mkdir(exist_ok=True)
    # Deterministic archives keep the exact Yosys and gated structural maps
    # available to an independent runner. No PDK data or VCD is transferred.
    (DEST/(name+'.v.gz')).write_bytes(gzip.compress(content,compresslevel=6,mtime=0))
    info=dict(name=name,top=meta['top'],sha256=digest,macros=meta['macros'],
              ungated_sha256=meta['netlist'],area_before_gating=meta['area_um2'])
    (DEST/(name+'.json')).write_text(json.dumps(info,indent=2)+'\n',newline='\n')
    print(name,digest,flush=True)


def unpack(name):
    base=name.removeprefix('core1050_')
    meta=json.loads((DEST/(base+'.json')).read_text())
    assert meta['name']==base
    data=gzip.decompress((DEST/(base+'.v.gz')).read_bytes())
    assert hashlib.sha256(data).hexdigest()==meta['sha256']
    if base in CG:
        assert meta['replicated_graph']==meta['reimported_graph']
        assert data.count(b'  CLKGATE_X1 ')==meta['replicated_icgs']+meta['macros']
        assert data.count(b'  DFF_X1 ')==meta['direct_clock_dffs']+meta['gated_dffs']
        assert data.count(b'  fakeram45_32x64 ')==meta['macros']
        assert meta['max_fanout']<=24
    assert re.findall(rb'^module\s+(\S+?)\s*\(',data,re.M)==[meta['top'].encode()]
    OUT.mkdir(exist_ok=True,parents=True)
    target=OUT/(name+'.v')
    if name in SPLIT and target.exists() and target.read_bytes()!=data:
        # A developer may have both the replay source and the audited
        # physical representation locally. Retain the former unchanged.
        assert hashlib.sha256(target.read_bytes()).hexdigest()==meta['ungated_sha256']
        target=OUT/f'{name}-pins.v'
    if target.exists():
        assert target.read_bytes()==data,'preserve existing map'
    else:
        target.write_bytes(data)
    print(name,meta['sha256'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['pack','unpack'])
    p.add_argument('names',choices=CASES+FEEDBACK+ROOM,nargs='+')
    args=p.parse_args()
    for name in args.names:
        assert name not in ROOM or args.mode=='unpack'
        (pack if args.mode=='pack' else unpack)(name)
