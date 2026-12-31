"""Use the same bit-pattern fixtures for both scaled upper PEs."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_cached import build, pack
from check_fast_vpu import exercise as exercise_original, stimuli


def cases():
    tests, _ = stimuli()
    # First-key signed zeros must match +0 + V. A masked key, however,
    # must pass -0 and both signs of subnormal U through unmodified.
    old = np.zeros(130, dtype='<f4')
    old[:2] = [-0., 1.]
    old[2:] = np.resize(np.array([-0., 0., -1.e-42, 1.e-42], dtype='<f4'), 128)
    v = np.resize(np.array([-0., 0., -2**-24, 2**-24], dtype='<f2'), 128)
    new = np.empty_like(old)
    new[:2] = [-0., 1.]
    new[2:] = v.astype('<f4') + np.float32(0)
    tests.append((True, np.float32(-0.), old, v, new))
    return tests


def run(lib, delay, tests):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        top = work / 'top.sv'
        top.write_text(f'module top; tb_kvfast_vpu #(.DELAY({delay})) t(); endmodule\n')
        cmd, env = build(work, lib, 'top', [
            'fp32_math.v', 'fp32_exp_pipe.v', 'kvfast_vpu.v', 'tb_kvfast_vpu.sv', str(top)])
        with (work / 'vectors.in').open('w') as f:
            print(len(tests), file=f)
            for first, score, old, v, new in tests:
                print(int(first), pack(score), *map(pack, old[:2]), *map(pack, new[:2]), file=f)
                for j in range(0, 128, 4):
                    print(pack(old[j+2:j+6]), pack(v[j:j+4]), pack(new[j+2:j+6]), file=f)
        job = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True, timeout=120)
        if job.returncode or job.stdout.count('PASS') != 4:
            raise RuntimeError((job.stdout, job.stderr))
        print(job.stdout.strip(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path)
    args = parser.parse_args()
    tests = cases()
    exercise_original(args.windows_library, 4, tests, reference=True)
    for delay in (0, 6):
        run(args.windows_library, delay, tests)
