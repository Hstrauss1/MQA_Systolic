"""Run independently streamed, shared and serialized paired cluster commands."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import PE, OUT as CACHE, build, check_numeric, pack, save, state, vectors, write_inputs

ASIC = CACHE.parent/'asic'
OUT = CACHE.parent/'cluster'


def run_case(work,cmd,env,mode,jobs=None,dump=False):
    args = [*cmd,f'+MODE={mode}']
    if dump:
        args.append('+DUMP')
    res = subprocess.run(args,cwd=work,env=env,capture_output=True,text=True)
    if res.returncode or 'PASS' not in res.stdout:
        raise RuntimeError((mode,res.stdout,res.stderr))
    lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for i,(n,case,stall,abort) in enumerate(jobs or [(8,'activation',0,0)]):
        assert next(lines)==['BEGIN',str(i)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        received = {}
        for j in (0,1,2,3,7,6,5,4):
            assert line[:2]==['R',str(j)] and len(line)==36
            received[j] = state(line[2:],1,4)
            line = next(lines)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,delay,active,hold = map(int,line[1:])
        assert kv==256 and steps==9 and active==36
        assert cycles==1295+outside+delay+hold
        if not stall and mode<3:
            assert cycles==(1295,1327,1551)[mode], (mode,cycles)
        if mode==3:
            assert delay>0
            if stall==2:
                assert hold>0
        actual = np.stack([received[j] for j in range(n)])
        rows.append((actual,cycles,case,stall,outside,delay,hold))
    assert next(lines,None) is None
    return rows


def main(lib):
    OUT.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        cmd,env = build(work,lib,'tb_asic',['sram_model.sv',*PE,'cached_pe.v','cached_store.v',
                 'cached_pair.v','cached_cluster.v','cached_cluster_overlap.v',
                 'cluster_fused_pe.v','cached_cluster_fused.v','tb_cluster_fused.sv'])
        with (ASIC/'rtl_pair.csv').open() as fd:
            expected = {row['source']:row['output_sha256'] for row in csv.DictReader(fd)}
        primary,details = [],[]
        for mode,protocol in enumerate(('independent','shared16','serial')):
            for label in ('baseline','reuse'):
                with np.load(ASIC.parent/'activations/source'/(label+'.npz')) as tensors:
                    q = tensors['q'][0,2040:2048]
                    k,v = tensors['k'][2040:2048],tensors['v'][2040:2048]
                with (work/'cached.in').open('w') as fd:
                    print('1\n8 0 0',file=fd)
                    for ki,vi in zip(k.reshape(-1,4),v.reshape(-1,4)):
                        print(pack(ki),pack(vi),file=fd)
                    for qi in q.reshape(-1,4):
                        print(pack(qi),file=fd)
                [(actual,cycles,_,_,outside,delay,hold)] = run_case(work,cmd,env,mode,dump=mode==0)
                raw,norm = check_numeric(actual,q[:,None],k,v,4)
                sig = hashlib.sha256(actual.tobytes()).hexdigest()
                assert sig==expected[label]
                if mode==0:
                    (ASIC/f'fused_{label}.vcd').write_bytes((work/'fused.vcd').read_bytes())
                    primary.append(dict(source=label,window_start=2040,tokens=8,head=0,
                        fused_cycles=cycles,fused_error=norm,output_sha256=sig))
                details.append(dict(source=label,protocol=protocol,cycles=cycles,stalls=0,
                    external_wait=outside,phase_wait=delay,uv_hold=hold,max_abs_raw=raw,
                    max_abs_normalized=norm,state_sha256=sig))
                print('PASS',label,protocol,cycles,flush=True)
            if mode==0:
                save(ASIC/'rtl_fused.csv',primary)
        jobs = [(8,'random',1,i) for i in (1,2,3)]+[(8,'random',2,0),(8,'late',0,0),(8,'tie',1,0)]
        write_inputs(work/'cached.in',(4,1,4,8,4),jobs)
        for actual,cycles,case,stalls,outside,delay,hold in run_case(work,cmd,env,3,jobs):
            raw,norm = check_numeric(actual,*vectors(8,1,case),4)
            details.append(dict(source=case,protocol='late_kv',cycles=cycles,stalls=stalls,
                external_wait=outside,phase_wait=delay,uv_hold=hold,max_abs_raw=raw,
                max_abs_normalized=norm,state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
        save(OUT/'rtl_fused.csv',details)
        print('PASS 3 interrupted and 3 late-KV complete jobs',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    main(parser.parse_args().windows_library)
