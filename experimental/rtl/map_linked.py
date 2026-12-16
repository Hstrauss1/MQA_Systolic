"""Map one input PE, one buffered PE and a shared KV store separately."""
import argparse
import csv
import json
from pathlib import Path

from estimate_cells import evaluate
from liberty_paths import attr, groups
from map_cells import ROOT, LIB, run

OUT=ROOT/'results/linked'
DESIGNS = {f'{label}{w}': (top,w,buffered)
           for w in (4,8)
           for label,top,buffered in [('link','linked_pe',1), ('kv','stationary_kv',0),
                                      ('edge','linked_pe',0)]}
DESIGNS['quiet4']=('linked_pe',4,1)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--node-wasi',type=Path)
    cli.add_argument('--design',nargs='+',choices=DESIGNS,default=list(DESIGNS))
    cli.add_argument('--timing-only',action='store_true')
    args=cli.parse_args()
    command=['node', str(args.node_wasi.resolve())] if args.node_wasi else ['yosys']
    OUT.mkdir(exist_ok=True,parents=True)
    areas={name:float(attr(body,'area','0')) for name,body in
           groups(LIB.read_text(encoding='utf8'),'cell')}
    for k in args.design:
        if not args.timing_only:
            run(k,command,directory=OUT,linked=DESIGNS[k])
        row=evaluate(k,areas,OUT)
        timing=json.loads((OUT/f'{k}_timing.json').read_text())['buffered']
        row['lookup_clips']=timing['counts']['clipped_lookups']
        for name,path in timing['paths'].items():
            row[name]=path['delay_ns'] if path else 0.0
        print(row,flush=True)
        with (OUT/f'{k}_estimate.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row)
            writer.writeheader()
            writer.writerow(row)


if __name__=='__main__':
    main()
