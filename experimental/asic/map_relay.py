"""Map non-PE logic at the same boundaries. Do not count a black box as a free PE."""
from pathlib import Path
import argparse
import csv
import os
import re
import subprocess

from map_arrays import OUT, ROOT


def run(case,heads,cmd,lanes=4):
    paired=case in ('ram','ff')
    name=f'{case}_h{heads}'+('_w8' if lanes==8 else '')
    out=OUT/'overlay'
    out.mkdir(parents=True,exist_ok=True)
    top='cached_pair' if paired else ('cached_roll' if case=='rolling' else 'cached_array')
    param=f'-set RELAY_SRAM {int(case=="ram")}' if paired else ''
    files=' '.join(f'experimental/rtl/{s}.v' for s in ('sram_blackbox','cached_store',top))
    lib='results/asic/platform/lib/NangateOpenCellLibrary_typical.lib'
    stem='results/asic/overlay/'+name
    script=(f'read_liberty -lib -ignore_miss_func {lib}; read_verilog -lib experimental/rtl/cached_pe.v; '
            f'read_verilog {files}; chparam -set H {heads} -set W {lanes} -set C 4 -set N 8 -set F {lanes} {param} {top}; '
            f'synth -top {top} -flatten -noabc; dfflibmap -liberty {lib}; '
            f'abc -nocleanup -liberty {lib} -constr experimental/rtl/map.constr; '
            f'clean; check -assert; stat -liberty {lib}; write_verilog -noattr -noexpr {stem}.v')
    with (out/(name+'.stdout')).open('wb') as f:
        subprocess.run(cmd+['-Q','-T','-q','-l',stem+'.log','-p',script],cwd=ROOT,
                       env=dict(os.environ,MQA_WASI_WORK='results/asic/overlay/tmp'),check=True,
                       stdout=f,stderr=subprocess.STDOUT)
    log=(out/(name+'.log')).read_text()
    data=(out/(name+'.v')).read_text()
    logic=float(re.findall(r'Chip area for module .*?:\s*([0-9.]+)',log)[-1])
    mem=len(re.findall(r'^\s*fakeram45_32x64\s+',data,re.M))
    pe=len(re.findall(r'^\s*cached_pe\s+',data,re.M))
    assert mem==(16+3*lanes//2 if case=='ram' else 16) and pe==heads*4,(mem,pe)
    return dict(case=case,heads=heads,positions=4,tokens=8,lanes=lanes,excluded_pes=pe,
                macros=mem,logic_um2=logic,memory_um2=mem*2285.32,
                overlay_um2=logic+mem*2285.32)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--portable',type=Path)
    p.add_argument('--rolling-only',action='store_true')
    p.add_argument('--wide',action='store_true',help='Measure the 8-lane H32 incremental cost')
    args=p.parse_args()
    cmd=['node','experimental/rtl/portable_tool.cjs',str(args.portable.resolve()),'yosys'] if args.portable else ['yosys']
    rows=[]
    if args.rolling_only and not args.wide:
        with (OUT/'overlay.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['case']!='rolling']
    for h in ((32,) if args.wide else (1,32)):
        cases=('broadcast','ram','rolling') if args.wide else ('broadcast','ram','ff','rolling')
        for name in (('rolling',) if args.rolling_only else cases):
            row=run(name,h,cmd,8 if args.wide else 4)
            print(row,flush=True)
            rows.append(row)
            with (OUT/('overlay8.csv' if args.wide else 'overlay.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=row)
                w.writeheader()
                w.writerows(rows)
