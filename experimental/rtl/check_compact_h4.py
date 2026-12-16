"""Replay the first four shared-KV SantaCoder heads on direct and dual."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_cached import PE, build, check_numeric, save, state, vectors, write_inputs
from check_compact import OUT, activation, oracle
from check_compact_direct import requests

H, C, N = 4, 4, 16
HERE = Path(__file__).resolve().parent


def compile_for(work, lib, name):
    dual = name=='h4_dual'
    tb = (HERE/('tb_compact_dual.sv' if dual else 'tb_compact_direct.sv')).read_text()
    assert tb.count('parameter C=4,H=1')==1
    tb = tb.replace('parameter C=4,H=1','parameter C=4,H=4')
    if dual:
        assert tb.count('compact_dual16 #')==1
        tb = tb.replace('compact_dual16 #','compact_dual_h4 #')
    file = work/'tb_h4.sv'
    file.write_text(tb)
    rtl = 'compact_dual_h4.v' if dual else 'cached_compact_direct.v'
    return build(work,lib,'tb_asic',['sram_model.sv',*PE,'cluster_fused_pe.v',rtl,str(file)])


def check(work,cmd,env,name,label,fixture,stall=0):
    dual = name=='h4_dual'
    args = [*cmd,'+MODE=0']
    if not stall:
        args.append('+DUMP')
    result = subprocess.run(args,env=env,cwd=work,text=True,capture_output=True)
    if result.returncode or 'PASS 1 commands' not in result.stdout:
        raise RuntimeError((name,label,result.stdout[-1200:],result.stderr[-1200:]))
    lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    assert next(lines)==['BEGIN','0']
    order = [*range(8),10,11,8,9,14,12,15,13] if dual else oracle(C)[0]
    output = {}
    for j in order:
        line = next(lines)
        assert line[:2]==['R',str(j)] and len(line)==36
        output[j] = state(line[2:],H,4)
    actual = np.stack([output[j] for j in range(N)]).astype('<f4')
    assert actual.shape==(N,H,130)
    raw,norm = check_numeric(actual,*fixture,4)
    sig = hashlib.sha256(actual.tobytes()).hexdigest()
    line = next(lines)
    assert line[0]=='T' and next(lines,None) is None
    cycles = int(line[1])
    row = dict(source=label,window_start=2032 if not stall else -1,
               tokens=N,head=0,heads=H,positions=C,protocol='independent',stalls=stall)
    row.update({name+'_cycles':cycles,name+'_error':norm})
    row.update(output_sha256=sig,raw_words=actual.size,active_head_keys=H*N*(N+1)//2,
               slots=36 if dual else 34)
    if dual:
        active,sources,kw,qw,ow = map(int,line[2:])
        assert active*H==row['active_head_keys'] and sources==4608
        row.update(source_reads=sources,kv_wait=kw,q_wait=qw,out_wait=ow)
    else:
        kv,steps,mixed,kw,qw,ow,outside,delay,active,hold = map(int,line[2:])
        assert kv==512 and steps==34 and active==row['active_head_keys']
        peak,reads,writes,sources = next(tuple(map(int,l.split()[1:]))
            for l in result.stdout.splitlines() if l.startswith('COUNT '))
        assert (peak,reads,writes,sources)==(4,0,0,8320)
        if not stall:
            assert [tuple(map(int,l.split()[1:])) for l in result.stdout.splitlines()
                    if l.startswith('SLOT ')]==requests(C)
        row.update(peak_sources=peak,link_reads=reads,link_writes=writes,source_reads=sources,
                   multi_source_slots=mixed,external_wait=outside,slot_wait=delay,uv_hold=hold)
    row.update(macros=2*N+3*C*H)
    if not stall:
        assert cycles==(4301 if dual else 4170)
        # Check that widening the design preserves the original first head.
        original = 'dual16' if dual else 'compact_direct'
        with (OUT/(original+'.csv')).open() as fd:
            known = {d['source']:d['output_sha256'] for d in csv.DictReader(fd)}
        assert hashlib.sha256(actual[:,0].tobytes()).hexdigest()==known[label]
        trace = work/('dual16.vcd' if dual else 'compact.vcd')
        (OUT/f'{name}_{label}.vcd').write_bytes(trace.read_bytes())
    print('PASS',name,label,cycles,'words',actual.size,'max error',norm,sig,flush=True)
    return row


def main(lib,stress):
    with tempfile.TemporaryDirectory() as tmp:
        cases = {}
        for name in ('h4_direct','h4_dual'):
            work = Path(tmp)/name
            work.mkdir()
            cmd,env = compile_for(work,lib,name)
            cases[name] = work,cmd,env,[]
        for label in ('baseline','reuse')+(('random',) if stress else ()):
            hashes = set()
            for name,(work,cmd,env,rows) in cases.items():
                if label=='random':
                    fixture = vectors(N,H,label)
                    write_inputs(work/'cached.in',(4,H,C,N,4),[(N,label,2,0)])
                else:
                    fixture = activation(work,N,H,label)
                got = check(work,cmd,env,name,label,fixture,int(label=='random')*2)
                rows.append(got)
                hashes.add(got['output_sha256'])
                if label!='random':
                    save(OUT/(name+'.csv'),rows)
                elif stress:
                    save(OUT/(name+'_checks.csv'),rows)
            assert len(hashes)==1, 'different head outputs'


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--stress',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    main(args.windows_library,args.stress)
