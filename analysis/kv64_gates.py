"""Independent pre-layout mapping and cycle replay with optional portable Yosys."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experimental/asic'))
from kv_map import BASE,LIB,TOPS,build,mapped_area,verify_outputs


def measure(top,args):
    if args.portable:
        os.environ['MQA_WASI_WORK']=f'results/asic/{top}_temp'
    folder=BASE/'runs'/top
    folder.mkdir(exist_ok=True,parents=True)
    graph=folder/'mapped.json'
    physical=BASE/f'{top}-physical.v'
    if not args.reuse:
        build(top,args.portable)
        tool=['node','experimental/rtl/portable_tool.cjs',str(args.portable.resolve()),'yosys'] if args.portable else ['yosys']
        script=(f'read_liberty -lib -ignore_miss_func {LIB}; '
                f'read_verilog experimental/rtl/sram_blackbox.v {physical.as_posix()}; '
                f'hierarchy -check -top {top}; write_json {graph.as_posix()}')
        subprocess.run([*tool,'-q','-p',script],check=True)
        argsim=['--windows-library',str(args.windows_library)] if args.windows_library else []
        subprocess.run([sys.executable,'-B',f'experimental/rtl/check_{top}.py',
                        '--vcd-dir',str(BASE/(top+'-activity')),*argsim],check=True)
    subprocess.run([sys.executable,'-B','experimental/asic/replay_scaled.py',top,'--graph',str(graph)],check=True)
    stats=json.loads((folder/'settled.json').read_text())
    w,h=re.search(r'SIZE\s+([\d.]+)\s+BY\s+([\d.]+)',(BASE/'platform/lef/fakeram45_32x64.lef').read_text()).groups()
    netlist=physical.read_text()
    verify_outputs(netlist)
    logic=mapped_area(netlist)
    macro=stats['banks']*float(w)*float(h)
    return dict(**stats,logic_um2=logic,sram_um2=round(macro,6),sum_um2=round(logic+macro,6),
                output_bits=sum(int(w)+1 if w else 1 for w in re.findall(
                    r'(?m)^  output (?:\[(\d+):0\] )?\w+;',netlist)),
                netlist_sha256=hashlib.sha256(physical.read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--portable',type=Path)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--reuse',action='store_true',help='Use local mapped graphs and VCDs for debugging only')
    args=parser.parse_args()
    assert ROOT==Path.cwd()
    rows=[measure(top,args) for top in TOPS]
    with (ROOT/'results/kv_stationary/gates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
