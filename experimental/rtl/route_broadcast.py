"""Route an isolated broadcast with real column fanout and check every source net."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from route_pe import HERE, ROOT, OUT, commands


def probe(c,prefix,wide):
    bits_per_beat=({196:128,326:64}[c] if wide else 16)
    name=('vector' if wide else 'fanout')+str(c)
    synth,pnr=commands('serial4',prefix)
    stem='results/route/'+name
    synth=[a.replace('serial4',name) for a in synth]
    synth[-1]=(f'read_verilog experimental/rtl/kv_broadcast_probe.v; '
               f'chparam -set C {c} -set BITS {bits_per_beat} kv_broadcast_probe; '
               'synth_ecp5 -top kv_broadcast_probe -run :map_luts; '
               'check -latchonly -assert; techmap -map +/lattice/latches_map.v; '
               'abc9 -nocleanup -W 300; clean; synth_ecp5 -top kv_broadcast_probe '
               f'-run map_cells: -json {stem}.json; check -assert; stat')
    pnr=[arg.replace('serial4',name) for arg in pnr]
    pnr[pnr.index('--freq')+1]='100'
    env=dict(os.environ,MQA_WASI_WORK=str(OUT/(name+'_tmp')))
    for step in (synth,pnr):
        with (OUT/(name+'.stdout')).open('ab') as f:
            subprocess.run(step,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    log=(OUT/(name+'-pnr.log')).read_text()
    assert 'Routing complete.' in log and 'Program finished normally.' in log
    data=json.loads((OUT/(name+'-report.json')).read_bytes())
    [f]=data['fmax'].values()
    u=data['utilization']
    ff=u['TRELLIS_FF']['used']
    assert ff>=bits_per_beat*c, ('receiver optimization',ff)
    # Count receiver D pins on each source in the synthesized netlist.
    module=json.loads((OUT/(name+'.json')).read_bytes())['modules']['kv_broadcast_probe']
    bits=module['netnames']['source']['bits']
    from collections import Counter
    sinks=Counter(net for cell in module['cells'].values() if cell['type']=='TRELLIS_FF'
                  for pin in ('DI','M') for net in cell['connections'].get(pin,[]))
    counts=[sinks[b] for b in bits]
    assert len(counts)==bits_per_beat and min(counts)>=c,counts
    return dict(columns=c,data_bits=bits_per_beat,min_sinks=min(counts),ff=ff,
                comb=u['TRELLIS_COMB']['used'],target_mhz=f['constraint'],mhz=f['achieved'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--portable',type=Path)
    p.add_argument('--wide',action='store_true',help='Share K and V in separate phases at full width')
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for c in (196,326):
        rows.append(probe(c,args.portable,args.wide))
        print(rows[-1],flush=True)
        path=OUT/('broadcast_wide.csv' if args.wide else 'broadcast.csv')
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
