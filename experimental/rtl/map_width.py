"""Generate comparable area and timing for the vector and dual-use PEs."""
import argparse
import csv
from pathlib import Path

from map_cells import run, ROOT, LIB
from estimate_cells import evaluate
from liberty_paths import attr, groups

OUT = ROOT/'results'/'width'
DESIGNS = dict(w1=(1,1), **{f'{kind}{w}':(w, w if kind=='b' else 1)
                             for w in (2,4,8,16) for kind in ('w','b')},
               **{f'c{w}':(w,w) for w in (1,2,4,8,16)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--node-wasi',type=Path)
    parser.add_argument('--design',choices=DESIGNS,nargs='+',default=list(DESIGNS))
    parser.add_argument('--timing-only',action='store_true')
    parser.add_argument('--modular',action='store_true')
    args = parser.parse_args()
    cmd = ['node', str(args.node_wasi.resolve())] if args.node_wasi else ['yosys']
    folder = OUT if not args.modular else OUT/'modular'
    folder.mkdir(parents=True,exist_ok=True)
    areas = {name:float(attr(detail,'area','0')) for name,detail in
             groups(LIB.read_text(encoding='utf8'),'cell')}
    for name in args.design:
        if not args.timing_only:
            run(name, cmd, width=DESIGNS[name],directory=folder,modular=args.modular)
        r = evaluate(name,areas,folder)
        print(r,flush=True)
        with (folder/f'{name}_estimate.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=r)
            writer.writeheader()
            writer.writerow(r)


if __name__=='__main__':
    main()
