"""Load the exact mapped structural Verilog and retain its scalar pin connections."""
from map_arrays import OUT, ROOT, TOPS
import argparse
from pathlib import Path
import subprocess
import os


def translate(name,portable):
    top=TOPS[name][0]
    tool=['node','experimental/rtl/portable_tool.cjs',str(portable.resolve()),'yosys'] if portable else ['yosys']
    net='results/asic/'+name
    script=('read_liberty -lib -ignore_miss_func results/asic/platform/lib/NangateOpenCellLibrary_typical.lib; '
            f'read_verilog experimental/rtl/sram_blackbox.v {net}.v; hierarchy -check -top {top}; '
            f'write_json {net}_gates.json')
    with (OUT/(name+'_read.log')).open('wb') as f:
        subprocess.run(tool+['-Q','-T','-p',script],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                       env=dict(os.environ,MQA_WASI_WORK=net+'_activity_tmp'),check=True)
    print(name,'ready',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--portable',type=Path)
    p.add_argument('names',nargs='+')
    args=p.parse_args()
    for design in args.names:
        translate(design,args.portable)
