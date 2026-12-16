"""Run the c4/c8 attention PE testbench on deterministic long decode streams.

Each input is one query and T keys/values, all binary16. Store raw binary32
prefix states for the independent postprocessing in check_long_accuracy.py.
"""
import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

from check_icarus import HERE
from check_pe import compile_pe

OUT = HERE.parents[1]/'results'/'width'/'long'
FILES = ('attention_pe.v', 'fp32_math.v', 'fp32_exp.v', 'fp32_exp_pipe.v', 'tb_attention_pe.sv')
CASES = {
    'normal': (8192, 0),
    'rising_max': (8192, 0),
    'tiny_tail': (4096, 0),
    'cancel_c4': (1024, 0),
    'cancel_c8': (1024, 0),
    'late_max_stalls': (2049, 1),
    'equal_logits': (4096, 0),
}


def stream(name, n):
    """Generate exactly the same input bits for both widths."""
    rng = np.random.default_rng(6000 + list(CASES).index(name))
    q = rng.normal(size=128).astype('f2')
    k, v = rng.normal(size=(2, n, 128)).astype('f2')
    idx = np.arange(n)
    if name == 'rising_max':
        # Exactly represent i / 2048 as a sum of two half-precision values.
        q.fill(0)
        q[:2] = 1
        k.fill(0)
        k[:, 0] = (idx // 16) / 128
        k[:, 1] = (idx % 16) / 2048
        v[:, 0] = np.where(idx < n // 2, 1, -1)
    elif name == 'tiny_tail':
        # Each late weight exp(-196/sqrt(128)) is below half an ULP at 1.
        q.fill(0)
        q[0] = 1
        k.fill(0)
        k[1:, 0] = -196
        v[:, 0] = 0
        v[0, 0] = 1
    elif name.startswith('cancel_'):
        # Exact score numerator for first half = 2^24 + 1 - 2^24.
        # The lane order deliberately loses the middle term on one design.
        cols = [0, 4, 8] if name == 'cancel_c4' else [0, 1, 4]
        q.fill(0)
        q[cols] = [4096, 1, -4096]
        k.fill(0)
        k[:n//2, cols] = [4096, 1, 4096]
        v[:, 0] = np.where(idx < n // 2, 1, -1)
    elif name == 'late_max_stalls':
        # A final outlier dominates the entire prefix and flushes prior mass.
        q.fill(1)
        k[-1].fill(16)
    elif name == 'equal_logits':
        k.fill(0)
        v[:, 0] = np.where(idx < n // 2, 1, -1)
    return q, k, v


def fixture_hash(q, k, v, stalls):
    h = hashlib.sha256(bytes([stalls]))
    for tensor in (q, k, v):
        h.update(tensor.tobytes())
    return h.hexdigest()


def rtl_hash():
    h = hashlib.sha256()
    for name in FILES:
        h.update((HERE/name).read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


def write_input(work, q, k, v, stalls):
    with (work/'pe.in').open('w', encoding='ascii', newline='\n') as f:
        f.write(f'{len(k)}\n')
        qq = q.view('u2')
        for i, (key, val) in enumerate(zip(k.view('u2'), v.view('u2'))):
            f.write(f'{int(i==0)} {stalls}\n')
            f.writelines('%04x %04x %04x\n' % t for t in zip(qq, key, val))


def simulate(mode, lib, names):
    signature = rtl_hash()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd, env = compile_pe(work, mode, lib)
        for name in names:
            n, stalls = CASES[name]
            q, k, v = stream(name, n)
            write_input(work, q, k, v, stalls)
            start = time.monotonic()
            print('START', mode, name, n, flush=True)
            subprocess.run(cmd, cwd=work, env=env, check=True, timeout=720)
            raw = (work/'pe.out').read_bytes()
            fields = [line.split() for line in raw.splitlines()]
            if len(fields) != n or any(len(line) != 132 for line in fields):
                raise ValueError(f'Incomplete simulation {mode} {name}')
            cycles = np.array([int(line[0]) for line in fields], dtype='u4')
            words = np.array([[int(s, 16) for s in line[1:]] for line in fields], dtype='u4')
            if not np.isfinite(words.view('f4')).all() or np.any(words.view('f4')[:, 2] < 1):
                raise ValueError(f'Invalid state {mode} {name}')
            if not stalls and not np.all(cycles == {'c4':114, 'c8':70}[mode]):
                raise ValueError(f'Unexpected cycle count {cycles.min()}–{cycles.max()}')
            np.savez_compressed(OUT / f'{mode}_{name}.npz', words=words, cycles=cycles,
                                rtl_sha256=signature, fixture_sha256=fixture_hash(q,k,v,stalls))
            print('SAVED', mode, name, n, 'keys', round(time.monotonic()-start, 2), 'seconds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path)
    parser.add_argument('--jobs', type=int, choices=(1,2), default=2)
    parser.add_argument('--cases', nargs='+', choices=list(CASES), default=list(CASES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(simulate, mode, args.windows_library, args.cases)
                   for mode in ('c4', 'c8')]
        for f in futures:
            f.result()
