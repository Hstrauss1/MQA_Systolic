"""Verify the accelerated tiled control against the unchanged tiled oracle."""
import argparse
import csv
from pathlib import Path
import tempfile

from check_cached import build
from check_kvbase import run

SOURCES = ['sram_model.sv', 'fp32_math.v', 'fp32_exp_pipe.v', 'kvfast_vpu.v',
           'kvbase.v', 'kvfastbase.v', 'tb_kvfastbase.sv']
MODES = ('causal', 'dense', 'decode')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path)
    parser.add_argument('--vcd-dir', '--trace', type=Path)
    parser.add_argument('--vcd-mode', choices=MODES, default='causal')
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        simulation = build(work, args.windows_library, 'tb_kvfastbase', SOURCES)
        if args.vcd_dir:
            rows = [run(work, simulation, args.vcd_mode, 'random', args.vcd_dir)]
        else:
            rows = [run(work, simulation, mode, 'random') for mode in MODES]
            for case in ('ties', 'jump', 'masked', 'heads'):
                rows.append(run(work, simulation, 'causal', case))
                assert rows[-1]['cycles'] == rows[0]['cycles']
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
