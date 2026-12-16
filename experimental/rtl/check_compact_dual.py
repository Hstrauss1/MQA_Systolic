"""Audit the equal-width dual-broadcast baseline against cached_compact."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import PE, build, check_numeric, save, state, vectors, write_inputs
from check_compact import OUT, activation


def run(work,cmd,env,mode,jobs,fixture=None):
    args = [*cmd,f'+MODE={mode}']
    if mode==0:
        args.append('+DUMP')
    res = subprocess.run(args,cwd=work,env=env,capture_output=True,text=True)
    if res.returncode or 'PASS' not in res.stdout:
        raise RuntimeError((mode,res.stdout[-1300:],res.stderr))
    lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for i,(n,case,stall,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(i)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        received = {}
        for j in (*range(8),10,11,8,9,14,12,15,13):
            assert line[:2]==['R',str(j)] and len(line)==36
            received[j] = state(line[2:],1,4)
            line = next(lines)
        assert line[0]=='T'
        cycles,active,sources,kw,qw,ow = map(int,line[1:])
        assert active==136 and sources==4608
        actual = np.stack([received[j] for j in range(n)])
        q,k,v = fixture if fixture is not None else vectors(n,1,case)
        raw,norm = check_numeric(actual,q,k,v,4)
        sig = hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest()
        if fixture is not None:
            # Two groups start after 64 and 128 Q cycles. One final
            # packet remains on the critical path after 36 slots per group.
            assert cycles==128+36*115+33+(0,46,512)[mode]
            with (OUT/'compact.csv').open() as fd:
                known = {d['source']:d['output_sha256'] for d in csv.DictReader(fd)}
            assert sig==known[case]
        rows.append(dict(source=case,window_start=2048-n if fixture is not None else -1,
            tokens=n,head=0,heads=1,positions=4,protocol=('independent','shared16','serial','late')[mode],
            stalls=stall,dual16_cycles=cycles,dual16_error=norm,output_sha256=sig,raw_words=actual.size,
            active_head_keys=active,slots=36,source_reads=sources,kv_wait=kw,q_wait=qw,out_wait=ow,macros=44))
        print('PASS',case,mode,cycles,norm,flush=True)
    assert next(lines,None) is None
    return rows


def test(lib):
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        cmd,env = build(work,lib,'tb_asic',['sram_model.sv',*PE,'cluster_fused_pe.v',
                        'compact_dual16.v','tb_compact_dual.sv'])
        for mode in (0,1,2):
            for label in ('baseline','reuse'):
                tensors = activation(work,16,1,label)
                rows.extend(run(work,cmd,env,mode,[(16,label,0,0)],tensors))
                if mode==0:
                    (OUT/f'dual16_{label}.vcd').write_bytes((work/'dual16.vcd').read_bytes())
                    save(OUT/'dual16.csv',rows)
        jobs = [(16,'random',1,i) for i in (1,2,3)]
        jobs += [(16,'random',2,0),(16,'late',0,0),(16,'tie',1,0)]
        write_inputs(work/'cached.in',(4,1,4,16,4),jobs)
        rows.extend(run(work,cmd,env,3,jobs))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'compact_dual_checks.csv',test(args.windows_library))
