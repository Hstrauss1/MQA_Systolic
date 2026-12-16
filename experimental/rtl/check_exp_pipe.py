"""Replay the exponential accuracy vectors in shuffled order at full issue rate."""
import argparse
from pathlib import Path
import random
import subprocess
import tempfile

from check_exp import vectors
from check_icarus import run, standalone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path, help='Icarus 13 Library path')
    args = parser.parse_args()
    inputs = vectors()
    random.Random(0xc1c1e).shuffle(inputs)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        target = work / 'exp_pipe.vvp'
        with (work / 'inputs.hex').open('w', encoding='ascii') as f:
            f.write(f'{len(inputs)}\n')
            f.writelines(f'{u:08x}\n' for u in inputs)
        top = 'tb_exp_pipe'
        sources = ['fp32_exp.v', 'fp32_exp_pipe.v', 'tb_exp_pipe.sv']
        if args.windows_library:
            vvp, env = standalone(args.windows_library.resolve(), work, target, top, sources)
        else:
            run('iverilog', '-g2012', '-Wall', '-s', top, '-o', target, *sources)
            vvp, env = 'vvp', None
        result = subprocess.run([vvp, target], cwd=work, env=env, text=True, stdout=subprocess.PIPE)
        print(result.stdout, end='')
        result.check_returncode()
        if f'PASS: {len(inputs)} exact results' not in result.stdout:
            raise RuntimeError('Incomplete pipelined exponential simulation')


if __name__ == '__main__':
    main()
