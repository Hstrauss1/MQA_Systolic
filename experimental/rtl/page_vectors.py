"""Common eight-query, N-page stimulus and ready/valid simulation."""
import hashlib
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from check_cached import build, pack, state
from check_wave_control import inputs


def prepare(work,lib,top,sources):
    assert re.fullmatch(r'[a-zA-Z_]\w*',top)
    options=work/'indicators.v'
    trace='`define TRACE_WAVE\n' if top in ('paged_wave','paged_overlap') else ''
    options.write_text(f'`define PAGE_TOP {top}\n`define SRAM_CHECK\n'+trace)
    return build(work,lib,'tb_page',[str(options),*sources,'tb_page.sv'])


def simulate(work,sim,source,pages,stalls=0,vcd=None):
    assert 1<=pages<=256 and stalls in (0,1)
    q,k,v=inputs(8*pages,1,source)
    q=q[-8:,0,:]
    with (work/'page.in').open('w',newline='\n') as f:
        print(pages,stalls,0x12608a3b,file=f)
        for ki,vi in zip(k.reshape(-1,4),v.reshape(-1,4)):
            print(pack(ki),pack(vi),file=f)
        for qi in q.reshape(-1,4):
            print(pack(qi),file=f)
    command,env=sim
    res=subprocess.run([*command,*(['+vcd'] if vcd else [])],cwd=work,
                       env=env,capture_output=True,text=True,timeout=900)
    if res.returncode or 'PASS' not in res.stdout:
        raise RuntimeError((source,pages,stalls,res.stdout[-1200:],res.stderr[-1000:]))
    lines=[row.split() for row in (work/'page.out').read_text().splitlines()]
    starts=[(int(row[1]),int(row[2])) for row in lines if row[0]=='P']
    assert [idx for idx,t in starts]==list(range(pages))
    outputs=[row for row in lines if row[0]=='O']
    assert [int(row[1]) for row in outputs]==list(range(264))
    actual=np.stack([state([*outputs[i][2:4],*[r[4] for r in outputs[i+1:i+33]]],1,4)[0]
                     for i in range(0,264,33)])
    assert actual.shape==(8,130)
    keys='cycles kv_cycles q_cycles output_cycles kv_wait q_wait out_wait'.split()
    assert lines[-1][0]=='T' and len(lines[-1])==len(keys)+1
    counts=dict(zip(keys,map(int,lines[-1][1:])))
    counts['kv_starts']=' '.join(str(t) for _,t in starts)
    counts['last_output']=counts['cycles']-1
    counts['input_sha256']=hashlib.sha256(b''.join(x.astype('<f2').tobytes() for x in (q,k,v))).hexdigest()
    assert (counts['kv_cycles'],counts['q_cycles'],counts['output_cycles'])==(pages*256,256,264)
    assert bool(counts['out_wait'])==bool(stalls)
    if vcd is not None:
        Path(vcd).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(work/'inputs.vcd',vcd)
    return (q,k,v),actual,counts
