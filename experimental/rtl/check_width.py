"""Verify wider data paths, including their precise FP32 reduction order."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import numpy as np

from check_pe import evaluate, write_vectors
from map_width import DESIGNS, OUT


def test(name, lib):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_vectors(work)
        data,rows = evaluate(work, name, lib, *DESIGNS[name])
    print(name,'II',int(rows[0]['mean_cycles'])+1,
          'worst normalized error',max(r['max_abs_normalized'] for r in rows),flush=True)
    return data,rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--windows-library',type=Path)
    cli.add_argument('--jobs',type=int,default=2)
    args=cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = {name:pool.submit(test,name,args.windows_library) for name in DESIGNS}
    rows=[]
    ref=results['w1'].result()[0]
    for name,future in results.items():
        data,part=future.result()
        if name.startswith('w'):
            np.testing.assert_array_equal(data.view('u4'),ref.view('u4'))
        if name.startswith('c'):
            reference = 'w1' if name=='c1' else 'b'+name[1:]
            np.testing.assert_array_equal(data.view('u4'),results[reference].result()[0].view('u4'))
        rows.extend(part)
    with (OUT/'numerics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('Verified',len(results),'widths,',sum(r['tokens'] for r in rows),'transactions')


if __name__=='__main__':
    main()
