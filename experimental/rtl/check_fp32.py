"""Bitwise comparison of combinational FP32 operators with NumPy binary32."""

import argparse
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from check_icarus import run, standalone


def vectors(work, count):
    rng = np.random.default_rng(20261215)
    # Signed zeros, denormals, normal boundaries, half-ulp ties, mantissa
    # carries, overflow, infinities, signaling and quiet NaNs.
    cases = [0, 1, 0x7fffff, 0x800000, 0x800001, 0xffffff, 0x1000000,
             0x33000000, 0x33800000, 0x33800001, 0x34000000, 0x3f000000,
             0x3f000001, 0x3f7fffff, 0x3f800000, 0x3f800001, 0x3f800002,
             0x3fc00000, 0x40000000, 0x7effffff, 0x7f7fffff, 0x7f800000,
             0x7f800001, 0x7fc01234]
    cases += [v | 0x80000000 for v in cases]
    directed = np.array(list(product(cases, repeat=2)), dtype=np.uint32)
    random = rng.integers(0, 1 << 32, size=(count, 2), dtype=np.uint32)
    # Force nearly cancelling finite operands as well as a wide range of
    # alignment gaps. Uniform raw bit patterns rarely exercise long shifts left.
    mixed = rng.integers(0, 1 << 32, size=(count, 2), dtype=np.uint32)
    exp = rng.integers(32, 255, size=count, dtype=np.uint32)
    gap = rng.integers(0, 32, size=count, dtype=np.uint32)
    mixed &= 0x807fffff
    mixed[:, 0] |= exp << 23
    mixed[:, 1] |= (exp - gap) << 23
    mixed[::2, 1] = (mixed[::2, 0] ^ 0x80000000) ^ rng.integers(
        0, 256, size=len(mixed[::2]), dtype=np.uint32)
    data = np.concatenate((directed, random, mixed))

    def flush(bits):
        result = bits.copy()
        result[(result & 0x7f800000) == 0] &= 0x80000000
        return result

    def reference(values):
        result = flush(values.view(np.uint32))
        result[np.isnan(values)] = 0x7fc00000
        return result

    x, y = flush(data).view(np.float32).T
    with np.errstate(all='ignore'):
        words = np.column_stack((data, reference(x + y), reference(x * y)))
    with (work / 'vectors.txt').open('w', encoding='ascii') as f:
        print(len(words), file=f)
        np.savetxt(f, words, fmt='%08x')
    return len(words)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path)
    parser.add_argument('--random', type=int, default=25000,
                        help='Number of vectors in each seeded random family')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        count = vectors(work, args.random)
        top = 'tb_fp32'
        files = ['fp32_math.v', 'tb_fp32.sv']
        target = work / 'fp32.vvp'
        if args.windows_library:
            vvp, env = standalone(args.windows_library.resolve(), work, target, top, files)
        else:
            run('iverilog', '-g2012', '-Wall', '-s', top, '-o', target, *files)
            vvp, env = 'vvp', None
        proc = subprocess.run([vvp, target], cwd=work, env=env, text=True, stdout=subprocess.PIPE)
        print(proc.stdout, end='')
        proc.check_returncode()
        if f'PASS: {count} add and {count} multiply vectors' not in proc.stdout:
            raise RuntimeError('Incomplete FP32 replay')
