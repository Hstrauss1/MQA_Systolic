"""Map the PE and controller to a supplied Liberty library with Yosys + ABC."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results'/'pe'
LIB = OUT/'cells.lib'
PE = 'fp32_math fp32_exp fp32_exp_pipe attention_pe'
TARGETS = {'pipe': ('attention_pe', PE, 1), 'direct': ('attention_pe', PE, 0),
           'ctrl': ('adaptive_prefill', 'adaptive_select prefill_sequencer adaptive_prefill', None)}


def run(name, command, *, width=None, directory=OUT, modular=False, linked=None):
    if linked is None:
        top, units, parameter = TARGETS[name if width is None else 'pipe']
    else:
        top, lanes, buffered = linked
        units = PE+' linked_pe' if top=='linked_pe' else 'linked_pe'
        parameter = None
    files = ' '.join(f'experimental/rtl/{u}.v' for u in units.split())
    rtl = '' if parameter is None else f'chparam -set PIPE_EXP {parameter} {top}; '
    if width:
        w,dot = width
        overlap = int(name.startswith('c'))
        rtl = f'chparam -set LANES {w} -set DOT_LANES {dot} -set OVERLAP {overlap} {top}; '
    if linked is not None:
        extra = f'-set BUFFERED {buffered} ' if top=='linked_pe' else ''
        if name.startswith('quiet'):
            extra += '-set ISOLATE 1 '
        rtl = f'chparam -set W {lanes} {extra}{top}; '
    stem = f'{directory.relative_to(ROOT).as_posix()}/{name}'
    flatten = '' if modular else '-flatten'
    script = (f'read_liberty -lib -ignore_miss_func results/pe/cells.lib; read_verilog {files}; '
              f'{rtl}synth -top {top} {flatten} -noabc; dfflibmap -liberty results/pe/cells.lib; '
              'abc -nocleanup -liberty results/pe/cells.lib -constr experimental/rtl/map.constr; '
              f'flatten; clean; check -assert; stat -liberty results/pe/cells.lib; write_json {stem}.json')
    with (directory/f'{name}.stdout').open('wb') as f:
        subprocess.run(command+['-Q','-T','-q','-l',stem+'.log','-p',script], cwd=ROOT,
                       check=True, stdout=f)
    path = directory/f'{name}.json'
    raw = path.read_text(encoding='utf8')
    # Some WASI builds send a buffered stat preamble to the JSON file.
    start = raw.index('{\n  "creator"')
    data = json.loads(raw[start:])
    if start:
        path.write_text(raw[start:], encoding='utf8')
    cells = {k:c for k,c in data['modules'][top]['cells'].items() if c['type'] != '$scopeinfo'}
    unmapped = {c['type'] for c in cells.values() if c['type'].startswith('$')}
    if unmapped:
        raise ValueError(unmapped)
    log = (directory/f'{name}.log').read_text(encoding='utf8')
    area = re.findall(r'Chip area for module .*?:\s*([0-9.]+)', log)[-1]
    print(name, top, len(cells), 'cells, area', area, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--node-wasi',type=Path)
    parser.add_argument('--target', choices=TARGETS)
    args = parser.parse_args()
    print('Library SHA256', hashlib.sha256(LIB.read_bytes()).hexdigest(), flush=True)
    cmd = ['node', str(args.node_wasi.resolve())] if args.node_wasi else ['yosys']
    for name in ([args.target] if args.target else TARGETS):
        run(name, cmd)
