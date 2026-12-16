"""Flatten and map the SRAM PE against the same cells as the register PE."""
import argparse
import os
from pathlib import Path
import subprocess

from map_cells import ROOT, PE


def run(w, tool):
    stem=f'results/sram/s{w}'
    path=ROOT/stem
    path.parent.mkdir(parents=True, exist_ok=True)
    inputs=' '.join(f'experimental/rtl/{p}.v' for p in (PE+' sram_blackbox payload_sram linked_pe').split())
    script=(f'read_liberty -lib -ignore_miss_func results/pe/cells.lib; read_verilog {inputs}; '
            f'chparam -set W {w} -set BUFFERED 1 -set SRAM 1 linked_pe; '
            'synth -top linked_pe -flatten -noabc; dfflibmap -liberty results/pe/cells.lib; '
            'abc -nocleanup -liberty results/pe/cells.lib -constr experimental/rtl/map.constr; '
            f'flatten; clean; check -assert; stat -liberty results/pe/cells.lib; write_json {stem}.json')
    args=tool+['-Q','-T','-q','-l',stem+'.log','-p',script]
    with path.with_suffix('.stdout').open('wb') as f:
        subprocess.run(args,cwd=ROOT,check=True,stdout=f,
                       env=dict(os.environ,MQA_WASI_WORK='results/sram/tmp'))
    print('Mapped',stem,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--portable',type=Path,help='YoWASP tool root for portable_tool.cjs')
    cli.add_argument('--width',nargs='+',type=int,choices=[4,8],default=[4,8])
    args=cli.parse_args()
    tool=['node','experimental/rtl/portable_tool.cjs',str(args.portable.resolve()),'yosys'] if args.portable else ['yosys']
    for width in args.width:
        run(width,tool)
