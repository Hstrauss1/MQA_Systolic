"""Assemble the local width study with observations, no tools or cell library."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
ZIP=ROOT/'results'/'mqa-width-study.zip'
INTRO="""# MQA width study

Open [the connected-array report](experimental/linked.md) first. The
[numerical audit](experimental/long-numerics.md) reports failures as well
as passes. [Cell energy](experimental/internal-power.md) and the
[earlier width sweep](experimental/width.md) describe independent cost terms.

This local snapshot includes source, experiment tables, raw long-stream
traces, compressed switching counts, timing reports and figures. It omits
the Liberty file, mapping netlists, build logs, tools and the rest of the
course repository. Use the setup instructions and library hash in
[the baseline report](experimental/pe-results.md#reproduce) to remap.

For quick checks with Python 3.10+ and NumPy, run from this directory.

```powershell
python -B analysis/check_linked_budget.py
python -B analysis/check_width_budget.py
python -B analysis/check_width_bursts.py --audit
python -B experimental/rtl/power_check.py
```

SHA256SUMS lists every other file in this archive.
"""


def inputs():
    yield 'README.md',INTRO.encode()
    for folder,extensions in (
        ('experimental',{'.md','.sv','.v','.constr','.svg','.py'}),
        ('analysis',{'.py'}),
        ('results/linked',{'.csv','.json'}),
        ('results/width',{'.csv','.svg','.json','.npz'}),
        ('results/pe',{'.csv','.json'}),
        ('results/power',{'.csv','.gz'}),
        ('results/contention',{'.csv'}),
    ):
        for p in sorted((ROOT/folder).rglob('*')):
            if p.suffix not in extensions or p.name.startswith('partial_'):
                continue
            if p.suffix=='.json' and not p.name.endswith(('_timing.json','_broadcast.json')):
                continue
            yield p.relative_to(ROOT).as_posix(),p.read_bytes()


def main():
    digests={}
    with ZipFile(ZIP,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for name,data in inputs():
            assert name not in digests
            digests[name]=sha256(data).hexdigest()
            z.writestr(name,data)
        z.writestr('SHA256SUMS',''.join(f'{h}  {name}\n' for name,h in digests.items()))
    with ZipFile(ZIP) as z:
        assert len(z.namelist())==len(digests)+1
        for name,h in digests.items():
            assert sha256(z.read(name)).hexdigest()==h
    print('Verified',len(digests),'files in',ZIP,ZIP.stat().st_size,'bytes')


if __name__=='__main__':
    main()
