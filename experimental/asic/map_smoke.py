"""Map the actual array interfaces and protocol with non-arithmetic leaf proxies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/asic'
TARGETS={
    'linked':('payload_sram linked_pe linked_array','-set SRAM 1',3),
    'cached':('cached_store cached_pe cached_array','-set N 8 -set F 4',22),
}


def map_case(case,tool):
    modules,settings,expected=TARGETS[case]
    top=f'{case}_array'
    stem=f'results/asic/{case}_smoke'
    files=['experimental/asic/proxy_math.v']+[
        'experimental/rtl/'+x+'.v' for x in ('attention_pe sram_blackbox '+modules).split()]
    lib='results/asic/platform/lib/NangateOpenCellLibrary_typical.lib'
    constr='experimental/rtl/map.constr'
    sources={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in [*files,lib,constr]}
    script=(f'read_liberty -lib -ignore_miss_func {lib}; read_verilog {" ".join(files)}; '
            f'chparam -set W 4 -set C 2 -set H 1 {settings} {top}; '
            f'synth -top {top} -flatten -noabc; dfflibmap -liberty {lib}; '
            f'abc -nocleanup -liberty {lib} -constr {constr}; '
            'hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; clean; check -assert; '
            f'stat -liberty {lib}; write_verilog -noattr -noexpr -nodec -nohex {stem}.v')
    print('Mapping proxy only',case,flush=True)
    with (ROOT/(stem+'.stdout')).open('wb') as out:
        subprocess.run(tool+['-Q','-T','-q','-l',stem+'.log','-p',script],cwd=ROOT,stdout=out,
                       env=dict(os.environ,MQA_WASI_WORK='results/asic/smoke_tmp'),check=True)
    path=ROOT/(stem+'.v')
    content=path.read_text(encoding='utf8')
    # Some WASI builds prepend a diagnostic banner to the output file.
    module=re.search(r'(?m)^module\s+(\S+?)\s*\(',content)
    if not module or module[1].split('\\')[-1]!=top:
        raise ValueError('Unexpected synthesized module')
    # chparam can leave a generated $paramod prefix on the flattened top.
    content='module '+top+'('+content[module.end():]
    # OpenSTA 2024 reads a structural subset with unsigned nets only.
    content=content.replace('  wire signed ','  wire ')
    if len(re.findall(r'(?m)^\s*fakeram45_32x64\s+',content))!=expected:
        raise ValueError('Unexpected proxy SRAM count')
    path.write_text('// PROXY MATH. For placement and routing smoke tests only.\n'+content,
                    encoding='utf8',newline='\n')
    (ROOT/(stem+'.json')).write_text(json.dumps(dict(source_sha256=sources,
        netlist_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),physical_smoke_only=True,
        script=script),indent=2)+'\n')
    print('Proxy',top,'banks',expected,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--wasi-root')
    cli.add_argument('--case',choices=TARGETS)
    args=cli.parse_args()
    tool=(['node','experimental/rtl/portable_tool.cjs',args.wasi_root,'yosys']
          if args.wasi_root else ['yosys'])
    for name in ([args.case] if args.case else TARGETS):
        map_case(name,tool)
