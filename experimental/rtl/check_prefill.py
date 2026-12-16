"""Replay the initial transfer counter through selection and tile issue."""
import argparse
import csv
from itertools import groupby
from pathlib import Path
import subprocess
import tempfile

from check_icarus import HERE, run, standalone


def vectors(work):
    src = HERE.parents[1]/'results/adaptive'
    with (src/'probes.csv').open() as f:
        jobs = [r for r in csv.DictReader(f) if r['max_delay']=='0']
    with (src/'probe_commands.csv').open() as f:
        commands = {k:list(g) for k,g in groupby(csv.DictReader(f),lambda r:r['case'])}
    fields = ('tokens cols slots cached_slots observed threshold slow_spill slow_group '
              'slow_hybrid fast_spill fast_group fast_hybrid selected_id').split()
    if len(jobs) != 120 or len(commands) != len(jobs):
        raise ValueError('Incomplete deployment experiment')
    with (work/'combined.txt').open('w', encoding='ascii') as out:
        print(len(jobs), file=out)
        for row in jobs:
            tiles = commands[row['case']]
            print(*(format(int(row[k]),'x') for k in fields), len(tiles), file=out)
            for t in tiles:
                print(*(format(int(t[k]),'x') for k in ('lo','hi','start','stop','local')),file=out)
    return len(jobs), sum(map(len,commands.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        jobs, commands = vectors(work)
        top = 'tb_adaptive_prefill'
        inputs = ['adaptive_select.v','prefill_sequencer.v','adaptive_prefill.v',top+'.sv']
        target = work/'combined.vvp'
        if args.windows_library:
            vvp, env = standalone(args.windows_library.resolve(), work, target, top, inputs)
        else:
            run('iverilog','-g2012','-Wall','-s',top,'-o',target,*inputs)
            vvp, env = 'vvp',None
        log = subprocess.check_output([vvp,target],cwd=work,env=env,text=True)
        print(log,end='')
        if f'PASS: {jobs} jobs, {commands} commands' not in log:
            raise ValueError('Incomplete integrated replay')
