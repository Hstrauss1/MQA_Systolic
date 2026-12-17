"""Synthesize explicit DFF clock gates. Replay the resulting mapped graphs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from map_arrays import ROOT, OUT, TOPS, SHARED

PAGED={
    'paged_wave':'paged_wave interleaved_scores systolic_scores fp32_math fp32_exp_pipe fast_vpu wave_banks sram_blackbox lean_upper',
    'expanded_cache':'fp32_math fp32_exp fp32_exp_pipe attention_pe sram_blackbox cached_store expanded_cache',
}
PAGED["paged_overlap"]="paged_overlap "+PAGED["paged_wave"]
CASES=('lean4','rolling2','cached','rolling','direct','paired2','paired','stripe4')+tuple(PAGED)
STUDY=OUT.parent/'stationary'
LIB='results/asic/platform/lib/NangateOpenCellLibrary_typical.lib'
CONSTRAINT='experimental/rtl/map.constr'
for case in ('lean4','stripe4'):
    TOPS[case]=('wave_array','', '')
for case,units in PAGED.items():
    TOPS[case]=(case,units,'')
for case in CASES:
    TOPS['icg_'+case]=TOPS[case]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def map_tile(case,portable,resume=False):
    name='icg_'+case
    top,units,extra=TOPS[case]
    if case in PAGED:
        params=''
    elif case in ('lean4','stripe4'):
        units=('wave_array interleaved_scores systolic_scores fp32_math fp32_exp_pipe '
               'fast_vpu wave_banks sram_blackbox lean_upper')
        params=f'-set W 4 -set H 1 -set N 8 -set L 4 -set QSTREAM 1 -set STRIPE 1 -set LEAN {int(case=="lean4")}'
    else:
        units=SHARED+' '+units
        columns=4 if case in ('rolling','direct','paired') else 2
        params=f'-set W 4 -set H 1 -set C {columns} {extra}'
    files=[f'experimental/rtl/{u}.v' for u in units.split()]
    inputs={s:digest(ROOT/s) for s in files+[LIB,CONSTRAINT]}
    path='results/asic/'+name
    override=f'chparam {params} {top}; ' if params else ''
    script=(f'read_liberty -lib -ignore_miss_func {LIB}; read_verilog {" ".join(files)}; '
            f'{override}synth -top {top} -flatten -noabc; '
            'clockgate -pos CLKGATE_X1 E:CK:GCK -min_net_size 12; '
            f'dfflibmap -liberty {LIB}; abc -nocleanup -liberty {LIB} -constr {CONSTRAINT}; '
            'clean; check -assert; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; '
            f'clean; stat -liberty {LIB}; write_verilog -noattr -noexpr -nohex -nodec {path}.v; '
            f'write_json {path}_gates.json')
    tool=['node','experimental/rtl/portable_tool.cjs',str(portable.resolve()),'yosys'] if portable else ['yosys']
    OUT.mkdir(parents=True,exist_ok=True)
    if not resume:
        subprocess.run(tool+['-Q','-T','-q','-l',path+'.log','-p',script],
                       env=dict(os.environ,MQA_WASI_WORK=path+'_tmp'),cwd=ROOT,check=True)
    log=(OUT/(name+'.log')).read_text()
    area=float(re.findall(r'Chip area for module .*?:\s*([0-9.]+)',log)[-1])
    file=OUT/(name+'.v')
    net=file.read_text()
    modules=re.findall(r'^module\s+(\S+?)\s*\(',net,re.M)
    assert len(modules)==1,modules
    if modules[0]!=top:
        assert modules[0].startswith(chr(92)+'$paramod') and modules[0].endswith(chr(92)+top),modules
    counts={t:len(re.findall(r'^\s*'+t+r'\s+',net,re.M)) for t in ['fakeram45_32x64','DFF_X1','CLKGATE_X1']}
    banks=counts['fakeram45_32x64']
    assert counts['CLKGATE_X1']>0 and counts['DFF_X1']>0 and banks>0
    assert all(digest(ROOT/s)==sig for s,sig in inputs.items())
    meta=dict(top=top,graph_top=modules[0].lstrip(chr(92)),script=script,inputs=inputs,logic_um2=area,area_um2=area+banks*2285.32,
              macros=banks,netlist=digest(file),graph_sha256=digest(OUT/(name+'_gates.json')),counts=counts)
    (OUT/(name+'_map.json')).write_text(json.dumps(meta,indent=2),newline='\n')
    print(case,counts,area,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['map','resume','replay'])
    ap.add_argument('cases',nargs='+',choices=CASES)
    ap.add_argument('--portable',type=Path)
    a=ap.parse_args()
    for c in a.cases:
        if a.action!='replay':
            map_tile(c,a.portable,a.action=='resume')
        else:
            from clocked_replay import replay
            replay(c)
