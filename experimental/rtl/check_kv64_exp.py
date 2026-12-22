"""Standalone regression of the model exponential against Decimal."""
import argparse
import math
from pathlib import Path
import random
import subprocess
import tempfile

from check_kv64 import build, oracle_exp, packet

HARNESS = """
module test_exp;
    `include "kv64_exp.svh"
    integer fd, out;
    reg [63:0] bits;
    initial begin
        fd=$fopen("bits.hex","r");
        out=$fopen("values.hex","w");
        while ($fscanf(fd,"%h",bits)==1)
            $fdisplay(out,"%016h",negative_exp(bits));
        $fclose(out);
        $fclose(fd);
        $finish;
    end
endmodule
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--windows-library', type=Path)
    args = parser.parse_args()
    rng = random.Random(392)
    xs = [-0., -math.inf, -1024., -745.13, -float.fromhex('0x1.7323e2c879bd9p0')]
    for x in [-2.**-54, -2.**-60, -math.ulp(0.), *[-math.log(2)*k for k in range(1,1078)]]:
        xs.extend([math.nextafter(x, -math.inf), x, math.nextafter(x, 0.)])
    xs.extend([-rng.random()*scale for scale in (1, 25, 750) for _ in range(750)])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        harness = work/'test_exp.sv'
        harness.write_text(HARNESS)
        (work/'bits.hex').write_text(''.join(packet([x])[::-1].hex()+'\n' for x in xs))
        cmd, env = build(work, args.windows_library, 'test_exp', [str(harness)])
        subprocess.run(cmd, cwd=work, env=env, check=True, timeout=90)
        out = (work/'values.hex').read_text().splitlines()
    assert len(out) == len(xs)
    for x, word in zip(xs,out):
        expected = packet([oracle_exp(x)])[::-1].hex()
        assert word == expected, (x, x.hex(), expected, word)
    print(f'PASS {len(xs)} exponential inputs')


if __name__ == '__main__':
    main()
