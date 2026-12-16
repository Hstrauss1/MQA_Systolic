"""Simulate the streaming schedule selector and optionally replay a decision CSV."""

import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

from check_icarus import run, standalone

MAX_COST = (1 << 64) - 1
COSTS = ('spill_est', 'group_est', 'hybrid_est')


def write_vectors(source, dest):
    """Encode decimal unsigned costs as fixed-width hex for Icarus."""
    count = 0
    with source.open(encoding='utf-8-sig', newline='') as src, dest.open('w', encoding='ascii') as out:
        reader = csv.DictReader(src)
        for field in (*COSTS, 'selected_id'):
            if (reader.fieldnames or []).count(field) != 1:
                raise ValueError(f'{source} requires exactly one {field} column')
        for row in reader:
            try:
                costs = [int(row[key]) for key in COSTS]
                winner = int(row['selected_id'])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{source}:{reader.line_num} invalid integer') from exc
            if not all(0 <= c <= MAX_COST for c in costs) or winner not in range(3):
                raise ValueError(f'{source}:{reader.line_num} invalid cost or schedule ID')
            out.write(' '.join(f'{c:016x}' for c in costs) + f' {winner}\n')
            count += 1
    if not count:
        raise ValueError(f'{source} contains no workloads')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path, help='Windows Icarus 13 Library path')
    parser.add_argument('--replay', type=Path, metavar='CSV', help='Replay decisions in addition to built-in tests')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        target = work / 'selector.vvp'
        vectors = work / 'decisions.hex'
        rows = write_vectors(args.replay, vectors) if args.replay else 0
        inputs = ['adaptive_select.v', 'tb_adaptive_select.sv']
        top = 'tb_adaptive_select'
        if args.windows_library:
            vvp, env = standalone(args.windows_library.resolve(), work, target, top, inputs)
        else:
            run('iverilog', '-g2012', '-Wall', '-s', top, '-o', target, *inputs)
            vvp, env = 'vvp', None
        command = [vvp, target]
        if rows:
            command.append(f'+REPLAY={vectors.name}')
        result = subprocess.run(command, cwd=work, env=env, stdout=subprocess.PIPE, text=True)
        print(result.stdout, end='')
        result.check_returncode()
        expected = f'PASS: 10 directed, 1024 seeded, 2 reset-aborts, {rows} replayed,'
        if expected not in result.stdout:
            raise RuntimeError('Incomplete selector simulation')


if __name__ == '__main__':
    main()
