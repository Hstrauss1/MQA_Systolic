"""Map the isolated four-lane upper PEs against one Nangate45 library.

From a clean checkout, stage the pinned cells with
python -B experimental/asic/platform_files.py
then run this script from the repository root with Yosys on PATH, or use
python -B analysis/kvfast_vpu_map.py --portable ../mqa-systolic-review
for Node and the YoWASP distribution. No SRAM, pad drivers, placement or
routing. The original interface supports backpressure and sends final
metadata after its vector. The streaming PE reserves input/output windows,
supports exact masked bypass and emits early and packet-aligned metadata.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT / 'experimental/rtl'
LIB = ROOT / 'results/asic/platform/lib/NangateOpenCellLibrary_typical.lib'
OUT = ROOT / 'results/kv_stationary/upper_area.csv'


def digest(*paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(path.read_bytes())
    return h.hexdigest()


def measure(portable, delay):
    original = delay is None
    top = 'score_vpu' if original else 'kvfast_vpu'
    param = 'LANES 4' if original else f'DELAY {delay}'
    files = ['fp32_math.v', 'fp32_exp_pipe.v', f'{top}.v']
    tool = (['node', str(RTL/'portable_tool.cjs'), str(portable.resolve()), 'yosys']
            if portable else ['yosys'])
    script = ('read_liberty -lib -ignore_miss_func cells.lib; '
              f'read_verilog -sv {" ".join(files)}; chparam -set {param} {top}; '
              f'synth -top {top} -flatten -noabc; dfflibmap -liberty cells.lib; '
              'abc -nocleanup -liberty cells.lib -constr map.constr; '
              'clean; check -assert; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; '
              'clean -purge; check -assert; tee -o area.txt stat -liberty cells.lib; '
              'write_verilog -noattr -noexpr -nohex -nodec net.v')
    with tempfile.TemporaryDirectory(prefix='kvfast-vpu-') as name:
        work = Path(name)
        shutil.copyfile(LIB, work/'cells.lib')
        for src in [*files, 'map.constr']:
            shutil.copyfile(RTL/src, work/src)
        job = subprocess.run([*tool, '-p', script], cwd=work, capture_output=True,
                             env=dict(os.environ, MQA_WASI_WORK=str(work/'abc_work')))
        if job.returncode:
            raise RuntimeError((job.stdout[-1500:], job.stderr[-1500:]))
        stats = (work/'area.txt').read_text()
        area = Decimal(re.findall(r'Chip area for module .*?:\s*([\d.]+)', stats)[-1])
        net = (work/'net.v').read_text()
        # Independently sum every instance's Liberty area in the emitted netlist.
        cells = Counter(re.findall(r'(?m)^  (\w+) (?![=\[])\S+\s+\($', net))
        sizes = dict(re.findall(r'(?ms)^\s*cell\s*\((\w+)\)\s*\{.*?\barea\s*:\s*([\d.]+)\s*;',
                                (work/'cells.lib').read_text()))
        if not cells or cells.keys() - sizes.keys():
            raise ValueError(f'Unmapped cells: {cells.keys() - sizes.keys()}')
        summed = sum(n*Decimal(sizes[cell]) for cell, n in cells.items())
        if abs(summed-area) > Decimal('0.000001'):
            raise ValueError(f'Inconsistent area: netlist {summed}, Yosys {area}')
        print(top, param, sum(cells.values()), 'cells', summed, 'um2', flush=True)
        return dict(top=top, lanes=4, delay='' if original else delay,
                    interface='backpressure' if original else 'reserved_windows',
                    metadata='terminal' if original else 'early_and_with_vector',
                    cells=sum(cells.values()), dffs=sum(n for c,n in cells.items() if c.startswith('DFF')),
                    area_um2=area, liberty_sum_um2=summed,
                    rtl_sha256=digest(*(work/f for f in files)), library_sha256=digest(work/'cells.lib'),
                    constraint_sha256=digest(work/'map.constr'), netlist_sha256=digest(work/'net.v'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portable', type=Path)
    args = parser.parse_args()
    manifest = (ROOT / 'experimental/asic/platform.sha256').read_text().splitlines()
    pinned = {path: sha for sha, path in (line.split() for line in manifest)}
    if not LIB.is_file() or digest(LIB) != pinned['lib/' + LIB.name]:
        raise SystemExit('Stage the pinned library with python -B experimental/asic/platform_files.py')
    rows = [measure(args.portable, d) for d in (None, 0, 6)]
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with OUT.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
