"""Build a local evidence bundle without model parameters or downloaded traces."""
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from package_width import ROOT, inputs

TARGET=ROOT/'results/mqa-system-study.zip'
INTRO="""# MQA implementation study

Start with [the findings](experimental/system-study.md). For the two independent
benchmarks see [trace projections](experimental/real-workloads.md) and
[SantaCoder attention replay](experimental/activations.md). For tools and
hardware assumptions see [the FPGA routing log](experimental/fpga.md).

This is a source and evidence snapshot. It includes derived timing and accuracy
tables, route reports, text configurations, and RTL. The configurations are
unconstrained experiments and are unsuitable for programming a board.
It excludes foundry libraries, downloaded model parameters, raw Azure request
records, tools and most intermediates. Use the original MQA_Systolic Git checkout
for the pinned code prompts. The included source files can be copied into
that checkout to rerun the experiments.

Run the following from this directory with Python and NumPy.

    python -B analysis/check_system_study.py
    python -B analysis/speedups.py
    python -B analysis/hybrid_bound.py
    python -B experimental/rtl/route_pe.py --audit

SHA256SUMS covers all other members.
"""


def files():
    for name,data in inputs():
        if name=='README.md':
            yield name,INTRO.encode()
        else:
            yield name,data
    yield 'experimental/rtl/portable_tool.cjs',(ROOT/'experimental/rtl/portable_tool.cjs').read_bytes()
    for folder,patterns in (
        ('data',['reuse_full_sweep.csv']),
        ('activations',['*.csv','host.json','inputs.json']),
        ('real',['*.csv','*.svg']),
        ('blockwise',['*.npz','*.csv','asic/*.csv','asic/*_timing.json']),
        ('sram',['*.csv','*_timing.json','w?_trace.txt','combined/*.csv',
                 'combined/*_timing.json','combined/*_inputs.json']),
        ('route',['*.csv','*-report.json','*-pnr.log','*.config']),
    ):
        for pattern in patterns:
            for path in sorted((ROOT/'results'/folder).glob(pattern)):
                if path.name in ('code.csv','conv.csv') or path.name.startswith('partial_'):
                    continue
                yield path.relative_to(ROOT).as_posix(),path.read_bytes()


def main():
    hashes={}
    with ZipFile(TARGET,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for name,content in files():
            assert name not in hashes
            assert not name.endswith(('.f16','.safetensors','.wasm','.lib','.lef'))
            assert 'activations/source' not in name and '/tmp/' not in name
            z.writestr(name,content)
            hashes[name]=sha256(content).hexdigest()
        z.writestr('SHA256SUMS',''.join(f'{h}  {name}\n' for name,h in hashes.items()))
    with ZipFile(TARGET) as z:
        assert len(z.namelist())==len(hashes)+1
        for name,h in hashes.items():
            assert sha256(z.read(name)).hexdigest()==h
    print('Verified',len(hashes),'files in',TARGET,TARGET.stat().st_size,'bytes')


if __name__=='__main__':
    main()
