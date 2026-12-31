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
ORIGINAL_TOPS=('kvphy','kvbase')
FAST_TOPS=('kvfast','kvfastbase')
TOPS=ORIGINAL_TOPS+FAST_TOPS


def sources(top):
    """Keep the original file order intact for reproducing the earlier maps."""
    assert top in TOPS
    names=['sram_blackbox','fp32_math','fp32_exp_pipe','score_vpu']
    if top in FAST_TOPS:
        names.extend([ORIGINAL_TOPS[FAST_TOPS.index(top)],'kvfast_vpu'])
    return ['experimental/rtl/'+f+'.v' for f in [*names,top]]


def mapped_area(netlist):
    """Portable ABC can truncate the parent's redirected stdout on Windows."""
    cells=dict(re.findall(r'\bcell\s*\((\w+)\)\s*\{.*?\barea\s*:\s*([\d.]+)\s*;',
                          (ROOT/LIB).read_text(),re.S))
    counts=Counter(re.findall(r'(?m)^  (\w+) (?![=\[])\S+\s+\($',netlist))
    assert counts.pop('fakeram45_32x64')>0 and counts and counts.keys()<=cells.keys()
    return round(sum(count*float(cells[name]) for name,count in counts.items()),6)


def verify_outputs(netlist):
    """A distinct driven net for each external bit, no assigns on outputs."""
    outputs=set()
    for bound,name in re.findall(r'(?m)^  output (?:\[(\d+):0\] )?(\w+);',netlist):
        if bound:
            outputs.update(f'{name}[{i}]' for i in range(1+int(bound)))
        else:
            outputs.add(name)
    assert outputs
    connections=Counter(re.findall(r'(?m)^    \.\w+\((\w+(?:\[\d+\])?)\)',netlist))
    missing=[k for k in outputs if connections[k]!=1]
    assert not missing,('aliased or multiply connected output bits',missing[:10])
    for line in re.findall(r'(?m)^  assign (.+)$',netlist):
        for token in re.findall(r'\b\w+(?:\[\d+\])?',line):
            assert token not in outputs,('alias on external net',line)
    print('independently driven output bits',len(outputs),flush=True)


def build(top, portable):
    keep = '-nocleanup ' if portable else ''
    files = sources(top)
    script = (f'read_liberty -lib -ignore_miss_func {LIB}; read_verilog -sv {" ".join(files)}; '
              f'synth -top {top} -flatten -noabc; dfflibmap -liberty {LIB}; '
              f'abc {keep}-liberty {LIB} -constr experimental/rtl/map.constr; '
              f'clean; check -assert; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; '
              # Each external bit gets its own driver, even when two output
              # address buses are aliases or one drives internal SRAM loads.
              # Rebuffering a multi-output net can introduce floating loops.
              # A distinct temporary cell type prevents the pad mapper from
              # skipping ports that happen to already use a library buffer.
              'clean -purge; iopadmap -bits -outpad KV_OUTPUT_DRIVER A:Z; '
              'chtype -set BUF_X4 t:KV_OUTPUT_DRIVER; clean -purge; check -assert; '
              f'stat -liberty {LIB}; '
              f'write_verilog -noattr -noexpr -nohex -nodec {BASE.as_posix()}/{top}.v')
    command = (['node','experimental/rtl/portable_tool.cjs',str(portable.resolve()),'yosys']
               if portable else ['yosys'])
    out = ROOT/BASE
    out.mkdir(exist_ok=True,parents=True)
    log = out/f'{top}.log'
    with log.open('wb') as f:
        subprocess.run([*command,'-p',script],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    clean,aliases=strip_dead_aliases((out/f'{top}.v').read_text())
    verify_outputs(clean)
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
