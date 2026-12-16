"""Stage a pinned Nangate45 platform for standalone OpenROAD."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'results'/'asic'/'platform'
LOCK=Path(__file__).with_name('platform.sha256')
REV='81a1a5bf6e18718e20945ebf44b687bebc7a966f'
BASE=f'https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/{REV}/flow/platforms/nangate45/'
FILES=['config.mk','lef/NangateOpenCellLibrary.tech.lef',
       'lef/NangateOpenCellLibrary.macro.mod.lef','lib/NangateOpenCellLibrary_typical.lib',
       'lef/fakeram45_32x64.lef','lib/fakeram45_32x64.lib','setRC.tcl','make_tracks.tcl',
       'tapcell.tcl','global_connect.tcl','grid_strategy-M1-M4-M7.tcl','fastroute.tcl',
       'rcx_patterns.rules']
LOCAL={'lib/NangateOpenCellLibrary_typical.lib':ROOT/'results/pe/cells.lib',
       'lib/fakeram45_32x64.lib':ROOT/'results/sram/fakeram45_32x64.lib',
       'lef/fakeram45_32x64.lef':ROOT/'results/sram/fakeram45_32x64.lef'}


def stage(name,check,lock):
    dst=DEST/name
    if dst.exists():
        data=dst.read_bytes()
    elif check:
        raise FileNotFoundError(dst)
    elif name in LOCAL and LOCAL[name].exists():
        data=LOCAL[name].read_bytes()
    else:
        with urlopen(BASE+name,timeout=60) as reply:
            data=reply.read()
    digest=hashlib.sha256(data).hexdigest()
    if not data or data.lstrip().startswith(b'<') or (lock and lock[name]!=digest):
        raise ValueError('Invalid content or hash for '+name)
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(data)
    print(name,len(data),digest,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    lock={line.split()[1]:line.split()[0] for line in LOCK.read_text().splitlines()}
    if set(lock)!=set(FILES):
        raise ValueError('Platform manifest mismatch')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name:stage(name,args.check,lock),FILES))
