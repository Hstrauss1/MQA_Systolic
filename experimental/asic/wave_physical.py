"""Export the replayed graph without partial debug aliases. Verify by reimporting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from map_arrays import ROOT,OUT


def graph(path):
    return json.loads(path.read_bytes())['modules']['wave_array']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design_id(module):
    # Canonicalize the Yosys bit ids in first-use order. Include the names,
    # directions and ordered pin bits of every endpoint, including SRAM.
    by_id={}
    h=hashlib.sha256()
    def push(label,ids):
        assert all(isinstance(i,int) for i in ids)
        h.update(repr((label,[by_id.setdefault(i,len(by_id)) for i in ids])).encode())
    for p,obj in sorted(module['ports'].items()):
        push((p,obj['direction']),obj['bits'])
    for name,obj in sorted(module['cells'].items()):
        assert not obj['parameters']
        for p,bits in sorted(obj['connections'].items()):
            push((name,obj['type'],p),bits)
    return h.hexdigest()


def emit(d,path,top='wave_array'):
    ports=d['ports']
    names={}
    with path.open('w',newline='\n') as f:
        print('module '+top+'('+', '.join(ports)+');',file=f)
        for p,obj in ports.items():
            width=len(obj['bits'])
            shape=f'[{width-1}:0] ' if width>1 else ''
            print(f"  {obj['direction']} {shape}{p};",file=f)
            for i,bit in enumerate(obj['bits']):
                label=p+('' if width==1 else f'[{i}]')
                if bit in names:
                    assert obj['direction']=='output'
                    print(f'  assign {label} = {names[bit]};',file=f)
                else:
                    names[bit]=label
        nets={n for cell in d['cells'].values() for bits in cell['connections'].values() for n in bits}
        for n in sorted(nets-set(names)):
            assert isinstance(n,int)
            names[n]=f'_{n+1000000}_'
            print(f'  wire {names[n]};',file=f)
        for name,cell in d['cells'].items():
            # Keep instance names to make the connectivity comparison direct.
            inst=name if re.fullmatch(r'[a-zA-Z_]\w*',name) else '\\'+name
            assert not re.fullmatch(r'_\d{7,}_',inst)
            terms=[]
            for pin,bits in cell['connections'].items():
                rhs=', '.join(names[n] for n in reversed(bits))
                if len(bits)>1:
                    rhs='{'+rhs+'}'
                terms.append(f'    .{pin}({rhs})')
            print('  '+cell['type']+' '+inst+' (\n'+',\n'.join(terms)+'\n  );',file=f)
        print('endmodule',file=f)


def run(portable,name='score4'):
    p=OUT/f'{name}-pins.v'
    d=graph(OUT/f'{name}_gates.json')
    key=design_id(d)
    meta=json.loads((OUT/f'{name}_map.json').read_text())
    part='qstream' if name=='score4' else name
    with (OUT.parent/f'stationary/resources_{part}.csv').open() as f:
        [mapped]=csv.DictReader(f)
    count=int(mapped['cells'])
    assert digest(OUT/f'{name}.v')==meta['netlist']==mapped['netlist_sha256']
    assert len(d['cells'])==count+40
    assert sum(cell['type']=='fakeram45_32x64' for cell in d['cells'].values())==40
    emit(d,p)
    del d
    print('Original connectivity',key,flush=True)
    tool=['node','experimental/rtl/portable_tool.cjs',str(portable.resolve()),'yosys'] if portable else ['yosys']
    script=('read_liberty -lib -ignore_miss_func results/asic/platform/lib/NangateOpenCellLibrary_typical.lib; '
            f'read_verilog experimental/rtl/sram_blackbox.v results/asic/{name}-pins.v; '
            f'hierarchy -check -top wave_array; check -assert; write_json results/asic/{name}-pins.json')
    subprocess.run(tool+['-q','-p',script],cwd=ROOT,check=True)
    result=design_id(graph(OUT/f'{name}-pins.json'))
    assert result==key,(key,result)
    record=dict(design=name,mapped_sha256=meta['netlist'],physical_sha256=digest(p),
                mapped_graph=key,reimported_graph=result,cells=count,macros=40)
    with (OUT.parent/f'stationary/{name}_graph.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(record),lineterminator='\n')
        w.writeheader()
        w.writerow(record)
    print('PASS',record)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--portable',type=Path)
    parser.add_argument('--stripe',action='store_true')
    parser.add_argument('--lean',action='store_true')
    args=parser.parse_args()
    run(args.portable,'lean4' if args.lean else 'stripe4' if args.stripe else 'score4')
