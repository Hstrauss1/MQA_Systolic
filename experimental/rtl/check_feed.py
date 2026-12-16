"""Verify peak vector and dot input bandwidth sensitivity in RTL."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from check_pe import compile_pe, write_vectors
from map_width import DESIGNS, OUT


def test(name, lib):
    w,d = DESIGNS[name]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_vectors(work)
        src = work/'pe.in'
        lines = src.read_text().splitlines()
        # Two consecutive keys from the late-maximum workload, no stalls.
        offset = 1 + 2*(1+7)*129
        src.write_text('2\n'+'\n'.join(lines[offset:offset+258])+'\n')
        command,env = compile_pe(work,name,lib)
        for port in (16,8,4,2,1):
            subprocess.run(command+[f'+PORT={port}'], cwd=work,env=env,
                           check=True,timeout=90,stdout=subprocess.PIPE)
            records = [x.split() for x in (work/'pe.out').read_text().splitlines()]
            assert len(records)==2 and all(len(r)==132 for r in records)
            values = [r[1:] for r in records]
            if port==16:
                base=values
            assert values==base
            # Count first QK assembly, then all UV beats except the first,
            # which can arrive during the score calculation on its own port.
            stride = 2 if name.startswith('c') else 3
            expected = (15 + 128//d*((d+port-1)//port) + d-1 + 3
                        + (128//w-1)*max(stride,(w+port-1)//port))
            ii = int(records[0][0])+1
            assert all(int(r[0])+1==expected for r in records), (name,port,ii,expected)
            rows.append(dict(design=name,width=w,dot_width=d,port=port,ii=ii))
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--windows-library',type=Path)
    args=cli.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda name:test(name,args.windows_library), DESIGNS))
    with (OUT/'feed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0][0])
        writer.writeheader()
        for part in results:
            writer.writerows(part)
            print(part[0]['design'],[r['ii'] for r in part])
