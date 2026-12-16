"""Synthesize and estimate the combined block-merge + 1RW SRAM PE."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from estimate_cells import BUFFERS
from liberty_paths import attr, groups, library, read_top
from map_cells import ROOT, LIB, PE
from sram_cost import OUT, NAME, validate, views
from sram_paths import buffered, delay


DIR=OUT/'combined'
TOP='block_sram_pe'
SERIAL='block_sram_serial'


def synth(w, tool, serial=False):
    top=SERIAL if serial else TOP
    block='' if serial else '-set BLOCK 32 '
    stem='results/sram/combined/'+('serial' if serial else 'b')+str(w)
    source=[f'experimental/rtl/{p}.v' for p in (PE+' sram_blackbox '+top).split()]
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source}
    files=' '.join(source)
    script=(f'read_liberty -lib -ignore_miss_func results/pe/cells.lib; read_verilog {files}; '
            f'chparam -set LANES {w} {block}{top}; '
            f'synth -top {top} -flatten -noabc; dfflibmap -liberty results/pe/cells.lib; '
            'abc -nocleanup -liberty results/pe/cells.lib -constr experimental/rtl/map.constr; '
            f'flatten; clean; check -assert; stat -liberty results/pe/cells.lib; write_json {stem}.json')
    args=tool+['-Q','-T','-q','-l',stem+'.log','-p',script]
    with (ROOT/(stem+'.stdout')).open('wb') as f:
        subprocess.run(args,cwd=ROOT,check=True,stdout=f,
                       env=dict(os.environ,MQA_WASI_WORK='results/sram/combined/tmp'))
    (ROOT/(stem+'_inputs.json')).write_text(json.dumps(dict(script=script,sha256=hashes),indent=2))
    print('Mapped',stem,flush=True)


def save(name,rows):
    with (DIR/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate(w,serial=False):
    stem=('serial' if serial else 'b')+str(w)
    hashes=json.loads((DIR/f'{stem}_inputs.json').read_text())['sha256']
    assert all(hashlib.sha256((ROOT/src).read_bytes()).hexdigest()==h for src,h in hashes.items())
    model,lef=views(False)
    params=validate(model,lef)
    areas={k:float(attr(b,'area','0')) for k,b in groups(LIB.read_text(encoding='utf8'),'cell')}
    name,top=read_top(DIR/f'{stem}.json')
    assert name==(SERIAL if serial else TOP)
    macros={n:c for n,c in top['cells'].items() if c['type']==NAME}
    assert len(macros)==(0 if serial else 2)+w//2
    assert len([n for n in macros if 'local_bank' in n])==w//2
    assert len([n for n in macros if 'total_bank' in n])==(0 if serial else 2)
    counts=Counter(c['type'] for c in top['cells'].values() if c['type'] not in (NAME,'$scopeinfo'))
    assert all(areas[k]>0 for k in counts)
    raw=sum(areas[k]*n for k,n in counts.items())
    log=(DIR/f'{stem}.log').read_text()
    found=re.findall(r'Chip area for module .*?:\s*([0-9.]+)',log)
    assert abs(raw-float(found[-1]))<1e-4
    lib=library(LIB,set(counts)|set(BUFFERS))
    changes=buffered(top,macros,lib,params)
    cells=raw+sum(areas[change['buffer']] for change in changes)
    ram=len(macros)*params['area_um2']
    report=delay(top,macros,lib,params,model)
    report['buffers']=changes
    report['cell_counts_raw']=counts
    (DIR/f'{stem}_timing.json').write_text(json.dumps(report,indent=2))
    (DIR/f'{stem}_buffered.json').write_text(json.dumps({'modules':{name:top}}))
    paths={k:r['delay_ns'] for k,r in report['paths'].items()}
    internal=max(t for k,t in paths.items() if 'input' not in k and 'output' not in k)
    row=dict(width=w,block=(0 if serial else 32),stdcells=sum(counts.values())+len(changes),
             registers=sum(v for k,v in counts.items() if k.startswith('DFF_')),
             macro_count=len(macros),buffers=len(changes),logic_um2=round(cells,3),
             sram_um2=round(ram,3),area_um2=round(cells+ram,3),period_ns=internal,
             max_path_ns=max(paths.values()),stdcell_clips=report['counters']['clipped_lookups'],
             ram_slew_clamps=report['counters']['ram_slew_clamps'],**paths)
    print(row,flush=True)
    save(f'{stem}_estimate.csv',[row])
    return row


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--portable',type=Path,help='YoWASP tool root for portable_tool.cjs')
    cli.add_argument('--width',nargs='+',type=int,choices=[4,8],default=[4,8])
    cli.add_argument('--timing-only',action='store_true')
    cli.add_argument('--serial',action='store_true')
    args=cli.parse_args()
    tool=['node','experimental/rtl/portable_tool.cjs',str(args.portable.resolve()),'yosys'] if args.portable else ['yosys']
    DIR.mkdir(exist_ok=True,parents=True)
    if not args.timing_only:
        for width in args.width:
            synth(width,tool,args.serial)
    rows=[evaluate(w,args.serial) for w in args.width]
    if set(args.width)=={4,8}:
        save('serial_area.csv' if args.serial else 'area.csv',rows)
