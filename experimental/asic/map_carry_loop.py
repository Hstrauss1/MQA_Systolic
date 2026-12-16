"""Map the two complete KV-stationary carry loops with the paired2 recipe.

Requires results/asic/{paired2_map.json,paired2.v,banked_array.v} and platform/.
From a clean output directory use --portable ../mqa-systolic-review.
Use --finish to verify and re-summarize existing maps.
"""
import argparse
from collections import Counter
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from map_arrays import ROOT, OUT, SHARED

LIB = 'results/asic/platform/lib/NangateOpenCellLibrary_typical.lib'
CONSTR = 'experimental/rtl/map.constr'
REFERENCE = OUT/'paired2_map.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recipe(mode):
    baseline = json.loads(REFERENCE.read_text())
    # Keep the generated frontend and exact downstream passes auditable.
    script = baseline['script']
    assert script.count('synth -top cached_many ') == 1
    assert script.endswith('results/asic/paired2.v')
    target = 'results/asic/carry'+str(mode)
    front = script[:script.index('read_verilog ')]
    back = script[script.index('synth -top cached_many '):]
    back = back.replace('synth -top cached_many ','synth -top carry_loop ')
    back = back.replace('results/asic/paired2.v',target+'.v')
    modules = (SHARED+' linked_pe payload_sram stationary_kv_sram stationary_refill carry_loop').split()
    files = [f'experimental/rtl/{s}.v' for s in modules]+['results/asic/banked_array.v']
    command = (front+f'read_verilog {" ".join(files)}; chparam -set REFILL {mode} carry_loop; '+back)
    sig = {p:sha(ROOT/p) for p in files+[LIB,CONSTR]}
    assert all(sig[p]==s for p,s in baseline['inputs'].items() if p in sig)
    return target,command,sig


def run(mode,prefix,finish):
    target,command,sig = recipe(mode)
    base = ROOT/target
    env = dict(os.environ,MQA_WASI_WORK=target+'_tmp')
    if not finish:
        if any(base.with_suffix(ext).exists() for ext in ('.log','.v','.stdout','.inputs')):
            raise FileExistsError(f'{target} outputs present. Use --finish to validate.')
        tool = ['node','experimental/rtl/portable_tool.cjs',str(prefix.resolve()),'yosys'] if prefix else ['yosys']
        with base.with_suffix('.inputs').open('x') as f:
            json.dump(sig,f,indent=2)
        with base.with_suffix('.stdout').open('xb') as f:
            print('mapping',target,flush=True)
            subprocess.run(tool+['-Q','-T','-q','-l',target+'.log','-p',command],
                check=True,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    assert json.loads(base.with_suffix('.inputs').read_text())==recipe(mode)[2]==sig
    net = base.with_suffix('.v')
    data = net.read_text()
    modules = re.findall(r'^module\s+(\S+?)\s*\(',data,re.M)
    assert len(modules)==1,modules
    if modules[0]!='carry_loop':
        assert modules[0].startswith(r'\$paramod') and modules[0].endswith(chr(92)+'carry_loop')
        data = data.replace('module '+modules[0],'module carry_loop',1)
    assert not re.search(r'^\s*(always|initial|function)\b',data,re.M)
    data = data.replace('  wire signed ','  wire ')
    if net.read_bytes()!=data.encode():
        net.write_text(data,newline='\n')
    log = base.with_suffix('.log').read_text()
    assert re.findall(r'Found and reported (\d+) problems?\.',log)[-1]=='0'
    area = float(re.findall(r'Chip area for module .*?:\s*([0-9.]+)',log)[-1])
    count = len(re.findall(r'^\s*fakeram45_32x64\s+',data,re.M))
    assert count==26,count
    manifest = dict(top='carry_loop',refill=mode,script=command,inputs=sig,logic_um2=area,
                    macros=count,area_um2=area+count*36.86*62,netlist=sha(net))
    path = OUT/(base.name+'_map.json')
    if path.exists():
        assert json.loads(path.read_text())==manifest, 'Stored manifest differs from map'
    else:
        path.write_text(json.dumps(manifest,indent=2))
    print(base.name,area,count,manifest['area_um2'],flush=True)
    return manifest


def main(args):
    modes = (2,0)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        data = list(pool.map(lambda n:run(n,args.portable,args.finish),modes))
    ref = json.loads(REFERENCE.read_text())
    assert sha(OUT/'paired2.v')==ref['netlist']
    assert all(sha(ROOT/path)==expected for path,expected in ref['inputs'].items())
    # Independently recompute all standard-cell and macro areas from the
    # emitted structural instances, Liberty cell areas, and the macro LEF.
    areas = {name:float(value) for name,value in re.findall(
        r'^\s*cell\s*\((\w+)\).*?^\s*area\s*:\s*([\d.]+)',
        (ROOT/LIB).read_text(),re.M|re.S)}
    lef = OUT/'platform/lef/fakeram45_32x64.lef'
    width,height = map(float,re.search(r'SIZE\s+([\d.]+) BY ([\d.]+)',lef.read_text()).groups())
    rows = []
    for name,record in zip(('paired2','carry2','carry0'),[ref,*data]):
        cells = Counter(re.findall(r'^  (\w+)\s+\S+\s+\($',(OUT/(name+'.v')).read_text(),re.M))
        macros = cells.pop('fakeram45_32x64')
        assert macros==record['macros']==26
        logic = sum(areas[k]*v for k,v in cells.items())
        assert abs(logic-record['logic_um2'])<1e-5
        assert abs(logic+macros*width*height-record['area_um2'])<1e-5
        rows.append(dict(case=name,standard_cells=sum(cells.values()),dffs=cells['DFF_X1'],
                         logic_um2=record['logic_um2'],macros=record['macros'],
                         sram_um2=round(record['area_um2']-record['logic_um2'],4),
                         area_um2=record['area_um2'],ratio_to_paired2=record['area_um2']/ref['area_um2'],
                         netlist_sha256=record['netlist'],lef_sha256=sha(lef)))
    dest = ROOT/'results/stationary/loop_area.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portable',type=Path)
    parser.add_argument('--jobs',type=int,choices=(1,2),default=2)
    parser.add_argument('--finish',action='store_true',help='Verify and summarize existing maps')
    main(parser.parse_args())
