"""Run Icarus using its standard driver or the standalone Windows 13 stages."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
import os

HERE = Path(__file__).resolve().parent


def run(*args, **kwargs):
    subprocess.run(args, cwd=HERE, check=True, **kwargs)


def standalone(prefix, work, target, top, inputs):
    # Use the compiler stages directly on Windows packages whose iverilog
    # driver crashes during cleanup. No automatic fallback on compile errors.
    ivl = prefix / 'lib' / 'ivl'
    env = dict(os.environ)
    env['PATH'] = str(prefix / 'bin') + os.pathsep + env['PATH']
    cfg = work / 'job.conf'
    modules = ['system', 'vhdl_sys', 'vhdl_textio', 'v2005_math', 'va_math', 'v2009']
    entries = [f'root:{top}', f'basedir:{ivl}',
               *(f'module:{ivl / name}.vpi' for name in modules),
               'generation:2012', 'generation:assertions', 'generation:xtypes',
               'generation:io-range-error', 'generation:icarus-misc',
               'ignore_missing_modules:false', 'iwidth:32', 'widthcap:65536',
               f'out:{target}']
    cfg.write_text('\n'.join(entries)+'\n', encoding='utf8')
    src = work / 'combined.v'
    with src.open('wb') as f:
        run(ivl/'ivlpp.exe', '-L', *inputs, stdout=f, env=env)
    run(ivl/'ivl.exe', f'-C{cfg}', f'-C{ivl / "vvp.conf"}', '--', src, env=env)
    return prefix/'bin'/'vvp.exe', env


def compare(out):
    expected = {}
    for name in ('stripes.csv', 'max_sensitivity.csv'):
        with (HERE.parents[1]/'results/decode'/name).open() as f:
            for r in csv.DictReader(f):
                key = (int(r['T']), int(r['bandwidth']), int(r['return_bw']),
                       int(r['exp_issue']), int(r['overlap_exp']=='True'),
                       int(r['stripes']), int(r['max_stages']))
                if expected.setdefault(key, int(r['cycles'])) != int(r['cycles']):
                    raise ValueError(f'Disagreement between sweeps for {key}')
    checked = set()
    for line in out.splitlines():
        if line.startswith('TIMING,'):
            values = tuple(map(int, line.split(',')[1:]))
            case = values[:-1]
            if expected[case] != values[-1]:
                raise ValueError((case, expected[case], values[-1]))
            checked.add(case)
    if len(checked) != 216:
        raise ValueError(f'Expected 216 timings, got {len(checked)}')
    print('PASS: 216 SystemVerilog resource schedules match the Python cycle counts.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path, help='Icarus 13 Library path')
    args = parser.parse_args()
    for top, inputs in [('tb_carry_row',['carry_row.v','tb_carry_row.sv']),
                        ('tb_schedule',['tb_schedule.sv'])]:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            target = work / 'job.vvp'
            if args.windows_library:
                vvp, env = standalone(args.windows_library.resolve(), work, target, top, inputs)
            else:
                run('iverilog', '-g2012', '-Wall', '-s', top, '-o', target, *inputs)
                vvp, env = 'vvp', None
            result = subprocess.check_output([vvp, target], cwd=HERE, env=env, text=True)
            if top == 'tb_schedule':
                compare(result)
            else:
                print(result, end='')
                if 'PASS: 8 configurations' not in result:
                    raise ValueError('Incomplete control simulation')
    print('All compiler and runtime stages exited successfully.')
