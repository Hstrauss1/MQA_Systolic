"""Compare the command sequencer with every host decision and ordered tile trace."""
import argparse
import csv
from dataclasses import fields
from pathlib import Path
import subprocess
import sys
import tempfile

from check_icarus import HERE, run, standalone

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from adaptive_prefill import Machine, Tile, plan


def encode(values):
    if any(v < 0 or v >= 1 << 32 for v in values):
        raise ValueError(f'Out-of-range command field {values}')
    return ' '.join(f'{v:08x}' for v in values)


def vectors(directory, output):
    with (directory / 'decisions.csv').open(encoding='utf-8-sig', newline='') as f:
        decisions = list(csv.DictReader(f))
    if not decisions or len({r['case'] for r in decisions}) != len(decisions):
        raise ValueError('Missing or duplicate decision cases')
    total = 0
    with (directory / 'commands.csv').open(encoding='utf-8-sig', newline='') as f, \
            output.open('w', encoding='ascii') as out:
        stream = csv.DictReader(f)
        out.write(f'{len(decisions)}\n')
        for row in decisions:
            case, policy = row['case'], int(row['selected_id'])
            machine = Machine(**{k.name: int(row[k.name]) for k in fields(Machine)})
            tiles = list(plan(machine, policy))
            if not tiles:
                raise ValueError(f'Case {case} selected an infeasible policy')
            geometry = machine.tokens, machine.cols, policy, machine.slots(policy)
            out.write(f'{encode(geometry)} {len(tiles)}\n')
            for tile in tiles:
                cmd = next(stream, None)
                if not cmd or cmd['case'] != case or int(cmd['selected_id']) != policy:
                    raise ValueError(f'Missing or misordered command in case {case} at offset {total}')
                actual = tuple(int(cmd[k.name]) for k in fields(Tile))
                if Tile(*actual) != tile:
                    raise ValueError(f'Case {case} field mismatch at offset {total}: {actual} vs {tile}')
                out.write(encode(actual) + '\n')
                total += 1
        if next(stream, None) is not None:
            raise ValueError('Unexpected commands after final decision')
    return len(decisions), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path, help='Icarus 13 Library path')
    parser.add_argument('--results', type=Path, default=ROOT / 'results' / 'adaptive',
                        help='Directory containing decisions.csv and commands.csv')
    parser.add_argument('--directed-only', action='store_true', help='Skip generated sweep replay')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        target = work / 'sequencer.vvp'
        replay = work / 'commands.hex'
        cases, commands = (0, 0) if args.directed_only else vectors(args.results, replay)
        top, inputs = 'tb_prefill_sequencer', ['prefill_sequencer.v', 'tb_prefill_sequencer.sv']
        if args.windows_library:
            vvp, env = standalone(args.windows_library.resolve(), work, target, top, inputs)
        else:
            run('iverilog', '-g2012', '-Wall', '-s', top, '-o', target, *inputs)
            vvp, env = 'vvp', None
        argv = [vvp, target]
        if cases:
            argv.append(f'+REPLAY={replay.name}')
        result = subprocess.run(argv, cwd=work, env=env, text=True, stdout=subprocess.PIPE)
        print(result.stdout, end='')
        result.check_returncode()
        if f'PASS: directed tests, {cases} replay jobs, {commands} replay commands,' not in result.stdout:
            raise RuntimeError('Incomplete sequencer simulation')


if __name__ == '__main__':
    main()
