"""Build the two scaled tiles with the same Yosys/ABC script and cells."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from physical_netlist import strip_dead_aliases

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('results/asic')
LIB = (BASE/'platform/lib/NangateOpenCellLibrary_typical.lib').as_posix()
TOPS=('kvphy','kvbase')


def mapped_area(netlist):
    """Portable ABC can truncate the parent's redirected stdout on Windows."""
    cells=dict(re.findall(r'\bcell\s*\((\w+)\)\s*\{.*?\barea\s*:\s*([\d.]+)\s*;',
                          (ROOT/LIB).read_text(),re.S))
    counts=Counter(re.findall(r'(?m)^  (\w+) (?![=\[])\S+\s+\($',netlist))
    assert counts.pop('fakeram45_32x64')>0 and counts and counts.keys()<=cells.keys()
    return round(sum(count*float(cells[name]) for name,count in counts.items()),6)


def build(top, portable):
    keep = '-nocleanup ' if portable else ''
    files = ['experimental/rtl/'+f+'.v' for f in
             ('sram_blackbox','fp32_math','fp32_exp_pipe','score_vpu',top)]
    script = (f'read_liberty -lib -ignore_miss_func {LIB}; read_verilog -sv {" ".join(files)}; '
              f'synth -top {top} -flatten -noabc; dfflibmap -liberty {LIB}; '
              f'abc {keep}-liberty {LIB} -constr experimental/rtl/map.constr; '
              f'clean; check -assert; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; '
              f'clean -purge; stat -liberty {LIB}; '
              f'write_verilog -noattr -noexpr -nohex -nodec {BASE.as_posix()}/{top}.v')
    command = (['node','experimental/rtl/portable_tool.cjs',str(portable.resolve()),'yosys']
               if portable else ['yosys'])
    out = ROOT/BASE
    out.mkdir(exist_ok=True,parents=True)
    log = out/f'{top}.log'
    with log.open('wb') as f:
        subprocess.run([*command,'-p',script],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    clean,aliases=strip_dead_aliases((out/f'{top}.v').read_text())
    target = out/f'{top}-physical.v'
    target.write_text(clean,newline='\n')
    area = re.findall(r"Chip area for module .*?:\s+([\d.]+)",log.read_text(errors='replace'))
    if portable:
        counted = mapped_area(clean)
        if area:
            assert abs(float(area[-1])-counted)<.01
        area = [counted]
    banks = len(re.findall(r'(?m)^  fakeram45_32x64 ',clean))
    assert banks and area, (top,banks,area)
    meta = dict(top=top,logic_um2=float(area[-1]),sram_banks=banks,removed_aliases=aliases,
                physical_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                source_sha256={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                               for p in [*files,LIB,'experimental/rtl/map.constr']})
    (out/f'{top}-map.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f"::notice title=Mapped {top}::logic_um2={area[-1]} banks={banks} netlist={meta['physical_sha256']}")


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('top',choices=TOPS)
    parser.add_argument('--portable',type=Path)
    args=parser.parse_args()
    build(args.top,args.portable)
