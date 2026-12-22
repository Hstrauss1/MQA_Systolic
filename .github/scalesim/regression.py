"""Reproduce the original SCALE-Sim CI runs without modifying the checkout.

Run with "history" in a full checkout to reconstruct golden.json. Retain the
compute report as text and SHA-256 the other reports and traces. This keeps
roughly 300 MB of traces out of the tree. Normalize CRLF to LF.
"""
import argparse
import configparser
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'scalesim_base'
CASES = ('calc', 'user_os', 'user_is', 'user_ws', 'sparsity')
COMPUTE = 'COMPUTE_REPORT.csv'


def history():
    revision = 'f3292c2028a02d6aa75d882a43ea92df20245e26'
    expected = {}
    for case in CASES:
        prefix = ('test/sparsity/golden_trace' if case == 'sparsity'
                  else 'test/general/golden_trace_' + case)
        paths = subprocess.check_output(
            ['git', 'ls-tree', '-r', '--name-only', revision, '--', prefix], cwd=ROOT)
        expected[case] = {}
        for path in paths.decode().splitlines():
            name = path.removeprefix(prefix + '/')
            data = subprocess.check_output(
                ['git', 'show', f'{revision}:{path}'], cwd=ROOT).replace(b'\r\n', b'\n')
            expected[case][name] = (data.decode('ascii') if name == COMPUTE
                                    else hashlib.sha256(data).hexdigest())
    return expected


def compute_matches(data, expected):
    # Python's sum() changed its floating-point accumulation in 3.12.
    # Only the last percentage varies. Check cycles, stalls and all other
    # fields exactly, even when a change leaves rounded utilization intact.
    prefix, util, suffix = data.decode('ascii').rsplit(',', 2)
    ref_prefix, ref_util, ref_suffix = expected.rsplit(',', 2)
    return (prefix == ref_prefix and suffix == ref_suffix and
            math.isclose(float(util), float(ref_util), rel_tol=0, abs_tol=1e-12))


def run(case):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        config = configparser.ConfigParser()
        cfg = BASE / 'configs' / ('sparsity.cfg' if case == 'sparsity' else 'scale.cfg')
        with cfg.open() as f:
            config.read_file(f)
        topology = HERE / 'default.csv'
        kind = 'conv'
        if case.startswith('user_'):
            topology = HERE / 'gemm.csv'
            kind = 'gemm'
            config['architecture_presets']['Dataflow'] = case[-2:]
            config['run_presets']['InterfaceBandwidth'] = 'USER'
        elif case == 'calc':
            topology = BASE / 'topologies/conv_nets/alexnet_part.csv'
            config['architecture_presets']['Dataflow'] = 'ws'
            config['run_presets']['InterfaceBandwidth'] = 'CALC'
        elif case == 'sparsity':
            topology = BASE / 'topologies/sparsity/alexnet_part.csv'
            config['sparsity']['RandomNumberGeneratorSeed'] = '40'
        # The old trace writer shells out to mkdir on missing directories.
        # Precreate this path so spaces in temporary filenames work too.
        out = work / 'regression'
        (out / 'layer0').mkdir(parents=True)
        config['general']['run_name'] = out.name
        with (work / 'run.cfg').open('w') as f:
            config.write(f)
        subprocess.run(
            [sys.executable, '-m', 'scalesim.scale', '-c', work / 'run.cfg',
             '-l', HERE / 'layout.csv', '-t', topology, '-i', kind, '-p', work],
            cwd=ROOT, check=True)
        if case == 'default':
            if not (out / COMPUTE).is_file():
                raise RuntimeError('The default run did not produce the compute report')
        else:
            errors = []
            golden = json.loads((HERE / 'golden.json').read_text())[case]
            for name, expected in golden.items():
                data = (out / name).read_bytes().replace(b'\r\n', b'\n')
                if name == COMPUTE:
                    if not compute_matches(data, expected):
                        errors.append(f'{name} expected {expected}, got {data!r}')
                    continue
                actual = hashlib.sha256(data).hexdigest()
                if actual != expected:
                    errors.append(f'{name} expected {expected}, got {actual}')
            if errors:
                raise RuntimeError('\n'.join(errors))
        print(f'PASS {case}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['default', *CASES, 'history'])
    case = parser.parse_args().case
    if case == 'history':
        print(json.dumps(history(), indent=2))
    else:
        run(case)
