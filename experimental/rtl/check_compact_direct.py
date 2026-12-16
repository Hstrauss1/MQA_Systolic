"""Verify direct-read bank selection against the original runs."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import PE, build, check_numeric, save, state, vectors, write_inputs
from check_compact import OUT, activation, oracle


def requests(c):
    column_keys = [sum((list(range(q+1)) for q in (j,3*c-2-2*j,c+1+2*j,4*c-1-j)),[])
                   for j in range(c)]
    return [(t,sum(1<<i for i in set(keys))) for t,keys in enumerate(zip(*column_keys))]


def run(work,cmd,env,c,h,mode,jobs,fixture=None,dump=False):
    n = 4*c
    order,_ = oracle(c)
    schedule = requests(c)
    args = [*cmd,f'+MODE={mode}']
    if dump:
        args.append('+DUMP')
    res = subprocess.run(args,cwd=work,env=env,capture_output=True,text=True)
    if res.returncode or 'PASS' not in res.stdout:
        raise RuntimeError((mode,res.stdout[-1300:],res.stderr))
    counts = iter(tuple(map(int,line.split()[1:])) for line in res.stdout.splitlines() if line.startswith('COUNT '))
    checks = [tuple(-1 if int(x)==0xffffffff else int(x) for x in line.split()[1:])
              for line in res.stdout.splitlines() if line.startswith('SLOT ')]
    if checks:
        assert checks==schedule
    lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    with (OUT/'compact_checks.csv').open() as fd:
        known = {(d['source'],int(d['positions']),d['protocol']):d for d in csv.DictReader(fd)}
    for i,(_,case,stall,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(i)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        received = {}
        for j in order:
            assert line[:2]==['R',str(j)] and len(line)==36
            received[j] = state(line[2:],h,4)
            line = next(lines)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,delay,active,hold = map(int,line[1:])
        assert kv==n*32 and steps==len(schedule) and active==h*n*(n+1)//2
        assert cycles==c*65+115*steps+outside+delay+hold
        peak,reads,writes,sources = next(counts)
        assert peak==c and not reads and not writes
        assert sources==64*sum(mask.bit_count() for t,mask in schedule)
        actual = np.stack([received[j] for j in range(n)])
        q,k,v = fixture if fixture is not None else vectors(n,h,case)
        raw,norm = check_numeric(actual,q,k,v,4)
        sig = hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest()
        protocol = ('independent','shared16','serial','late')[mode]
        original = known[case,c,protocol]
        assert sig==original['output_sha256']
        assert cycles==int(original['compact_cycles'])
        assert sources==int(original['source_reads'])+int(original['link_reads'])
        rows.append(dict(source=case,window_start=2048-n if fixture is not None else -1,
            tokens=n,head=0,heads=h,positions=c,protocol=protocol,
            stalls=stall,compact_direct_cycles=cycles,compact_direct_error=norm,output_sha256=sig,raw_words=actual.size,
            active_head_keys=active,slots=steps,peak_sources=peak,link_reads=reads,link_writes=writes,
            source_reads=sources,multi_source_slots=mixed,external_wait=outside,slot_wait=delay,
            uv_hold=hold,macros=2*n+3*c*h))
        print('PASS',case,c,h,mode,cycles,norm,sources,flush=True)
    assert next(lines,None) is None
    return rows


def test(lib,c,h,primary):
    n = 4*c
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        path = work/'tb_case.sv'
        path.write_text(f'module tb_case; tb_asic #(.C({c}),.H({h})) top(); endmodule\n')
        cmd,env = build(work,lib,'tb_asic' if primary else 'tb_case',
                       ['sram_model.sv',*PE,'cluster_fused_pe.v','cached_compact_direct.v',
                        'tb_compact_direct.sv',str(path)])
        if primary:
            for mode in (0,1,2):
                for label in ('baseline','reuse'):
                    tensors = activation(work,n,h,label)
                    result = run(work,cmd,env,c,h,mode,[(n,label,0,0)],tensors,mode==0)
                    rows.extend(result)
                    if mode==0:
                        (OUT/f'compact_direct_{label}.vcd').write_bytes((work/'compact.vcd').read_bytes())
                        save(OUT/'compact_direct.csv',rows)
        jobs = [(n,'random',1,i) for i in (1,2,3)]
        jobs += [(n,'random',2,0),(n,'late',0,0),(n,'tie',1,0)] if primary else [(n,'random',2,0)]
        write_inputs(work/'cached.in',(4,h,c,n,4),jobs)
        rows.extend(run(work,cmd,env,c,h,3,jobs))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows = test(args.windows_library,4,1,True)
    rows.extend(test(args.windows_library,3,2,False))
    save(OUT/'compact_direct_checks.csv',rows)
