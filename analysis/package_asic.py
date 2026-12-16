"""Create a local, checksummed snapshot without tools, PDK libraries or weights."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'results/mqa-asic-study.zip'
INTRO="""# MQA cached attention comparison

Read [the main report](experimental/implementation.md), then [the snapshot
of the physical runs](results/asic/physical-status.md). The include list
covers the mapped arrays, gate input waveforms, numerical summaries, timing
and power estimates, and current full-array OpenROAD logs. A log can be
partial. See each stage marker before using its results.

The evidence package is an overlay for the MQA_Systolic checkout. It
excludes PDK and tool binaries, downloaded weights, raw request files and
most intermediates. The VCDs carry inputs to the hardware tests on short
public-code windows. Rerun platform_files.py before remapping or translating
the gate netlists. Offline checks can start with the following commands.

    python -B experimental/asic/activity_compare.py
    python -B experimental/asic/equal_power.py --self-test
    python -B experimental/asic/route_report.py
    python -B analysis/check_gap.py

SHA256SUMS covers the archive at creation time, before rerunning scripts.
"""


def members():
    yield 'README.md',INTRO.encode()
    yield 'CLUSTERED_ATTENTION.md',(ROOT/'CLUSTERED_ATTENTION.md').read_bytes()
    for directory,patterns in (
        ('analysis',['*.py']),
        ('.github/workflows',['attention-asic.yml']),
        ('experimental/asic',['native-batch.json','netlists/*.json','netlists/*.v.gz']),
        ('results/cluster',['*.csv','*.vcd']),
        ('experimental',['**/*'+s for s in ('.md','.py','.v','.sv','.tcl','.sdc','.sha256',
                                            '.constr','.cjs','.svg')]),
        ('results/asic',['*.csv','*_map.json','*_smoke.json','input_checks.json','*.v','*.vcd',
                         '*-power*.log','physical-status.md','gated_icarus.log','probe-power.tar.gz',
                         'unit/*.csv','unit/*_inputs.json','unit/*_timing.json']),
        ('results/gap',['*.csv','*.json']),
        ('results/cached',['*.csv']),
        ('results/real',['*.csv']),
        ('results/activations',['*.csv','inputs.json']),
        ('results/sram',['*.csv','*_timing.json','combined/*.csv','w*_trace.txt']),
        ('results/linked',['*.csv','*_timing.json']),
        ('results/width',['*.csv','*_timing.json']),
        ('results/pe',['*.csv','*_timing.json']),
        ('results/power',['*.csv']),
    ):
        for pattern in patterns:
            for path in sorted((ROOT/directory).glob(pattern)):
                if not path.is_file() or path.name in ('code.csv','conv.csv') or path.name.startswith('partial_'):
                    continue
                assert path.resolve().is_relative_to(ROOT)
                yield path.relative_to(ROOT).as_posix(),path.read_bytes()


def main():
    hashes={}
    tmp=TARGET.with_suffix('.part')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for name,blob in members():
            assert name not in hashes and not name.endswith(('.lef','.lib','.exe','.wasm','.safetensors'))
            hashes[name]=sha256(blob).hexdigest()
            z.writestr(name,blob)
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in hashes.items()))
    with ZipFile(tmp) as z:
        for name,expected in hashes.items():
            assert sha256(z.read(name)).hexdigest()==expected,name
        assert len(z.namelist())==len(hashes)+1
        for name in ('experimental/implementation.md','results/asic/physical-status.md',
                     'results/asic/activity_budgets.csv','results/asic/gated_power.csv',
                     'results/gap/banked_summary.csv','results/cached/stagger_summary.csv'):
            assert name in hashes,name
    tmp.replace(TARGET)
    print('Verified',len(hashes),'members in',TARGET,TARGET.stat().st_size,'bytes')


if __name__=='__main__':
    main()
