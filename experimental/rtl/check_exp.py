"""Compare fp32_exp_neg against host double-precision math.exp on binary32 inputs."""
import argparse
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from check_icarus import run, standalone


def bits(x):
    return struct.unpack('>I', struct.pack('>f', x))[0]


def value(u):
    return struct.unpack('>f', struct.pack('>I', u))[0]


def vectors():
    data = {0, 0x80000000, 0x80000001, 0x807fffff, 0x80800000, 0xff7fffff,
            0x7f800000, 0xff800000, 0x7fc00000, 0xffa12345, bits(1), bits(0.5)}
    # Check neighboring representable inputs around every segment transition
    # and interior midpoints through the normal-output range.
    for i in range(126*128+1):
        u = bits(-float(i) * math.log(2) / 128)
        data.update((u-1, u, u+1, bits(-(i+0.5)*math.log(2)/128)))
    for exp in range(255):
        u = 0x80000000 | (exp << 23)
        data.update((u, u+1, u+0x7fffff))
    rng = random.Random(0xE770)
    for _ in range(12000):
        data.update((bits(-rng.random()), bits(-100*rng.random()),
                     rng.randrange(0x80000000, 0xff800000)))
    return sorted(data)


def verify(inputs, results):
    if len(inputs) != len(results):
        raise AssertionError(f'Expected {len(inputs)} outputs, received {len(results)}')
    worst = (0.0, 0.0)
    relative = 0.0
    ulps = flushed = 0
    for u, out in zip(inputs, results):
        x, actual = value(u), value(out)
        if math.isnan(x):
            if out != 0x7fc00000:
                raise AssertionError(f'NaN input {u:08x} gave {out:08x}')
            continue
        ref = math.exp(min(x, 0.0))
        if not 0 <= out <= bits(1.0):
            raise AssertionError(f'Out of range for x={x}: {out:08x}')
        if x >= 0 or ref < 2.0**-126:
            if out != (bits(1.0) if x >= 0 else 0):
                raise AssertionError(f'Clamp or tail mismatch at x={x}')
            flushed += int(x < 0)
        else:
            relative = max(relative, abs(actual-ref)/ref)
            ulps = max(ulps, abs(out-bits(ref)))
        worst = max(worst, (abs(actual-ref), x))
    print(f'Absolute error max {worst[0]:.9g} at x={worst[1]:.9g}')
    print(f'Normal-output max relative error {relative:.9g}, max ULP distance {ulps}')
    print(f'Zero tail checked on {flushed} inputs including negative infinity')
    if worst[0] >= 1e-5 or ulps > 1:
        raise AssertionError('Approximation outside acceptance threshold')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path, help='Icarus 13 Library path')
    args = parser.parse_args()
    inputs = vectors()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        target = work / 'exp.vvp'
        with (work / 'inputs.hex').open('w', encoding='ascii') as f:
            f.write(f'{len(inputs)}\n')
            f.writelines(f'{u:08x}\n' for u in inputs)
        top, sources = 'tb_exp', ['fp32_exp.v', 'tb_exp.sv']
        if args.windows_library:
            vvp, env = standalone(args.windows_library.resolve(), work, target, top, sources)
        else:
            run('iverilog', '-g2012', '-Wall', '-s', top, '-o', target, *sources)
            vvp, env = 'vvp', None
        subprocess.run([vvp, target], cwd=work, env=env, check=True)
        outputs = (work / 'outputs.hex').read_text(encoding='ascii').splitlines()
        verify(inputs, [int(word, 16) for word in outputs])


if __name__ == '__main__':
    main()
