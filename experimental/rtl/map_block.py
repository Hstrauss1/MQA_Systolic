"""Map block and matched serial wrappers using the project's shared flow."""
import argparse
import csv
import hashlib
import os
from pathlib import Path

from map_cells import LIB, PE, ROOT, TARGETS, run
from estimate_cells import evaluate, groups, attr

OUT=ROOT/'results/blockwise/asic'
CASES={
    'serial4':('block_serial_pe',PE+' block_serial_pe',None),
    'block4':('block_attention_pe',PE+' block_attention_pe',None),
    'serial8':('block_serial8',PE+' block_serial_pe block_attention_pe block_asic8',None),
    'block8':('block_merge8',PE+' block_serial_pe block_attention_pe block_asic8',None),
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',nargs='+',choices=list(CASES),default=list(CASES))
    parser.add_argument('--wasi-root',type=Path)
    parser.add_argument('--estimate-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['MQA_WASI_WORK']='results/blockwise/asic/tmp'
    cmd=['yosys']
    if args.wasi_root:
        cmd=['node','experimental/rtl/portable_tool.cjs',str(args.wasi_root),'yosys']
    TARGETS.update(CASES)
    print('Library SHA256',hashlib.sha256(LIB.read_bytes()).hexdigest(),flush=True)
    areas={name:float(attr(detail,'area','0')) for name,detail in
           groups(LIB.read_text(encoding='utf8'),'cell')}
    results=[]
    failures=[]
    for mode in args.target:
        print('Starting',mode,flush=True)
        if not args.estimate_only:
            run(mode,cmd,directory=OUT)
        try:
            row=evaluate(mode,areas,directory=OUT)
        except (AssertionError,ValueError) as error:
            print('Estimate error',mode,repr(error),flush=True)
            failures.append(mode)
            continue
        print(row,flush=True)
        results.append(row)
        with (OUT/'estimates.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerows(results)
    if failures:
        raise RuntimeError(f'Incomplete estimates for {failures}')


if __name__=='__main__':
    main()
