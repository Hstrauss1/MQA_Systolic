"""Pin-level macro estimate for one linked column's Q/U payload SRAM."""

import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.request import urlopen

import numpy as np

from check_icarus import HERE, run, standalone
from liberty_paths import groups, attr, numbers

OUT = HERE.parents[1]/'results/sram'
NAME = 'fakeram45_32x64'
REV = '81a1a5bf6e18718e20945ebf44b687bebc7a966f'
BASE = f'https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/{REV}/flow/platforms/nangate45'
HASHES = {'lib':'78749bfc16598494fb7c10491d96f5e6dbcb155afc8844687bd5c18109d79652',
          'lef':'e0007608c5373918db19e645a1a7aa3a3d0d089309885a20412114a7536a1603'}


def views(fetch):
    result = {}
    for ext, checksum in HASHES.items():
        path = OUT/f'{NAME}.{ext}'
        if path.exists():
            data = path.read_bytes()
        elif fetch:
            with urlopen(f'{BASE}/{ext}/{path.name}', timeout=45) as response:
                data = response.read()
        else:
            raise FileNotFoundError(f'Use --fetch to obtain {path.name}')
        if hashlib.sha256(data).hexdigest()!=checksum:
            raise ValueError(f'Unexpected hash: {path}')
        if not path.exists():
            path.write_bytes(data)
        result[ext] = data.decode('utf8')
    return result['lib'],result['lef']


def validate(lib,lef):
    [(name,cell)] = groups(lib,'cell')
    assert name==NAME==re.search(r'MACRO (\w+)',lef)[1]
    width,height=map(float,re.search(r'SIZE ([.\d]+) BY ([.\d]+)',lef).groups())
    area=float(attr(cell,'area'))
    assert abs(width*height-area)<1e-6
    assert attr(lib,'time_unit')=='1ns' and attr(lib,'leakage_power_unit').lower()=='1nw'
    assert attr(lib,'current_unit')=='1uA' and attr(lib,'voltage_unit')=='1V'
    assert 'capacitive_load_unit(1,ff)' in ''.join(lib.split())
    assert attr(cell,'word_width')=='64' and attr(cell,'address_width')=='5'
    pins = dict(list(groups(cell,'pin'))+list(groups(cell,'bus')))
    physical = dict(re.findall(r'PIN (\S+)\s+DIRECTION (\w+)',lef))
    wanted={'rd_out':64,'wd_in':64,'w_mask_in':64,'addr_in':5,'we_in':1,'ce_in':1,'clk':1}
    assert wanted.keys()==pins.keys()
    for pin,size in wanted.items():
        block=pins[pin]
        for i in range(size):
            key=pin if size==1 else f'{pin}[{i}]'
            assert physical[key].lower()==attr(block,'direction')
        if pin=='rd_out':
            assert attr(block,'timing_type')=='rising_edge'
            cq=scalar(block,'cell_rise')
            assert cq==scalar(block,'cell_fall')
        elif pin!='clk':
            constraints={attr(t,'timing_type'):scalar(t,'rise_constraint') for _,t in groups(block,'timing')}
            assert constraints=={'setup_rising':0.05,'hold_rising':0.05}
            assert all(scalar(t,'fall_constraint')==0.05 for _,t in groups(block,'timing'))
    assert {'VDD','VSS'}<=physical.keys()
    # All non-clock input arcs have the same signed energy in this view,
    # including both conditional WD and mask polarities.
    energies={}
    loads={}
    for p in wanted.keys()-{'rd_out'}:
        energies[p]=set(scalar(arc,key) for _,arc in groups(pins[p],'internal_power')
                        for key in ('rise_power','fall_power'))
        loads[p]=float(attr(pins[p],'capacitance'))
    ck_fj,=energies.pop('clk')
    ck_ff=loads.pop('clk')
    data_fj,=set.union(*energies.values())
    data_ff,=set(loads.values())
    return dict(area_um2=area,clock_internal_fj_per_edge=ck_fj,clock_ff=ck_ff,
                signal_internal_fj_per_edge=data_fj,signal_ff=data_ff,
                leakage_nw=float(attr(cell,'cell_leakage_power')),voltage=float(attr(lib,'nom_voltage')),
                clk_q_ns=cq,min_period_ns=float(attr(cell,'min_period')),setup_ns=0.05,hold_ns=0.05)


def scalar(block,key):
    [(kind,table)]=groups(block,key)
    assert kind=='scalar'
    value,=numbers(table,'values')
    return value


def stimulus(work,w):
    rng=np.random.default_rng(312)
    k,v=rng.normal(size=(2,17,128)).astype('<f2')
    q=rng.normal(size=(13,128)).astype('<f2')
    score=q.astype('f8')@k[:16].astype('f8').T/np.sqrt(128.)
    numerator=(np.exp(score-score.max(axis=1,keepdims=True))@v[:16].astype('f8')).astype('<f4')
    with (work/'sram.in').open('w') as f:
        for query,state in zip(q.reshape(-1,w),numerator.reshape(-1,w)):
            print(query.tobytes()[::-1].hex(),state.tobytes()[::-1].hex(),file=f)


def measure(w,lib,params):
    top=f'tb_sr{w}'
    files=['sram_model.sv','payload_sram.v','tb_sram_trace.sv']
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        target=work/'trace.vvp'
        if lib:
            vvp,env=standalone(lib.resolve(),work,target,top,files)
        else:
            run('iverilog','-g2012','-s',top,'-o',target,*files)
            vvp,env='vvp',None
        stimulus(work,w)
        trace=subprocess.check_output([vvp,target],cwd=work,env=env,text=True,timeout=60)
    assert 'PASS' in trace
    ii=15+w+384//w
    banks=3 if w==4 else 4
    last={}
    counts=Counter()
    reads,writes=Counter(),Counter()
    for line in trace.splitlines():
        if not line.startswith('PIN '):
            continue
        _,time,bank,ce,we,addr,data=line.split()
        t,b=int(time),int(bank)
        assert (t==0 and b not in last) or t==last[b][0]+1
        vector=(int(ce)<<70)|(int(we)<<69)|(int(addr,16)<<64)|int(data,16)
        if t>=ii:
            delta=last[b][1]^vector
            counts['edges']+=delta.bit_count()
            counts['rises']+=(delta&vector).bit_count()
            counts['clocks']+=1
            if int(ce):
                (writes if int(we) else reads)[t//ii,b]+=1
        last[b]=(t,vector)
    assert counts['clocks']==12*banks*ii
    assert all(reads[slot,b]==writes[slot,b]==96//banks for slot in range(1,13) for b in range(banks))
    v2=params['voltage']**2
    ck=ii*banks*(2*params['clock_internal_fj_per_edge']+v2*params['clock_ff'])/1000
    signals=(counts['edges']*params['signal_internal_fj_per_edge']+
             counts['rises']*v2*params['signal_ff'])/12000
    leak=params['leakage_nw']*banks*ii*5.*1e-6
    (OUT/f'w{w}_trace.txt').write_text(trace)
    return dict(lanes=w,banks=banks,capacity_bits=2048*banks,payload_bits=6144,
                macro_area_um2=params['area_um2']*banks,cycles=ii,period_ns=5.,measured_slots=12,
                reads_per_slot=96,writes_per_slot=96,signal_edges=counts['edges'],signal_rises=counts['rises'],
                clock_pj=ck,signals_pj=signals,leakage_pj=leak,subtotal_pj_per_slot=ck+signals+leak)


def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--windows-library',type=Path)
    cli.add_argument('--fetch',action='store_true')
    args=cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    params=validate(*views(args.fetch))
    save('view.csv',[params])
    results=[measure(w,args.windows_library,params) for w in (4,8)]
    save('cost.csv',results)
    for result in results:
        print(result)
