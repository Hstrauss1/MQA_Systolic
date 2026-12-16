"""Exercise a single dual-broadcast netlist with concurrent and deferred Q inputs."""
import argparse
import csv
from collections import defaultdict
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_cached import build,check_numeric,pack,PE,state,vectors,save

BASE=Path(__file__).resolve().parents[2]/'results'
OUT=BASE/'cluster'
ASIC=BASE/'asic'
ORDER=(0,1,2,3,6,4,7,5)


def inputs(case):
    if case not in ('baseline','reuse'):
        return vectors(8,1,case)
    with np.load(BASE/'activations/source'/(case+'.npz')) as t:
        return t['q'][0,2040:2048,None,:],t['k'][2040:2048],t['v'][2040:2048]


def exercise(work,cmd,env,jobs,serial=False,trace=False,fused=False,shared=0):
    with (work/'cached.in').open('w') as f:
        print(len(jobs),file=f)
        for case,stalls,abort in jobs:
            q,k,v=inputs(case)
            print(8,stalls,abort,file=f)
            for i,j in zip(k.reshape(-1,4),v.reshape(-1,4)):
                print(pack(i),pack(j),file=f)
            for t in q.reshape(-1,4):
                print(pack(t),file=f)
    options=(['+SERIAL'] if serial else [])+(['+TRACE'] if trace else [])
    if shared:
        options+=['+SHARED16']+(['+PRIORITY'] if shared==2 else [])
    p=subprocess.run([*cmd,*options],cwd=work,env=env,text=True,capture_output=True,timeout=600)
    if p.returncode or 'PASS' not in p.stdout:
        raise ValueError((p.stdout,p.stderr))
    slots=defaultdict(list)
    for line in (work/'launch.out').read_text().splitlines():
        job,g,s,key,t=map(int,line.split())
        assert g in (0,1) and s==len(slots[job,g])
        assert key==(s if s<2+2*g else s-(2+2*g))
        slots[job,g].append(t)
    records=[]
    lines=iter(x.split() for x in (work/'cached.out').read_text().splitlines() if x.strip())
    for job,(case,stalls,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(job)]
        line=next(lines)
        if abort:
            while line[0]=='R':
                line=next(lines)
            assert line==['ABORT',str(abort)]
            continue
        states={}
        for i in ORDER:
            assert line[:2]==['R',str(i)] and len(line)==36
            states[i]=state(line[2:],1,4)
            line=next(lines)
        assert line[0]=='T'
        cycles,kw,qw,ow,parallel_fill,concurrent,beat_overlap,dual_reads,uv_wait=map(int,line[1:])
        # K0 before Q on a shared link. With unconditional Q priority the
        # first five Q rows go before K1, so K1 can't prime before t=224.
        shift=256*serial+32*bool(shared)
        late=(13+int(fused)) if shared==1 else 0
        for g in (0,1):
            times=slots[job,g]
            assert len(times)==10 and min(np.diff(times))>=115
            if not stalls:
                expect=[shift+64*(1+g)+int(not fused)+115*i+late*(i>0)
                        +33*(i>=2+2*g)*(not fused) for i in range(10)]
                assert times==expect,(times,expect)
        a,b=slots[job,0],slots[job,1]
        assert all(b[i]-a[i]>=64 for i in range(2))
        assert all(a[i]<=b[i] for i in range(10))
        assert all(b[i]<a[i+1] for i in range(9))
        if not uv_wait:
            assert concurrent==sum(max(0,min(x,y)+115-max(x,y)) for x in a for y in b)
        if stalls==2 and fused:
            assert uv_wait>0
        if not stalls:
            expected=shift+128+10*115+33+34*(not fused)+late
            assert cycles==expected and ow==uv_wait==0
            assert parallel_fill==(0 if serial or shared else 192)
            assert (concurrent+late,beat_overlap,dual_reads)==((1086,304,0) if fused else (1053,281,2))
        actual=np.stack([states[i] for i in range(8)])
        raw,norm=check_numeric(actual,*inputs(case),4)
        digest=hashlib.sha256(actual.tobytes()).hexdigest()
        name='dual'+('_fused' if fused else '')+('_serial' if serial else ('','_shared16','_priority')[shared])
        records.append(dict(design=name,source=case,stalls=stalls,
                cycles=cycles,kv_beats=256,q_beats=256,out_beats=264,concurrent_input_beats=parallel_fill,
                kv_wait=kw,q_wait=qw,out_wait=ow,uv_wait=uv_wait,group_steps=20,live_pe_keys=36,masked_pe_keys=4,
                simultaneous_compute_cycles=concurrent,simultaneous_data_cycles=beat_overlap,
                same_kind_dual_read_cycles=dual_reads,launch_a=' '.join(map(str,a)),launch_b=' '.join(map(str,b)),
                raw_error=raw,normalized_error=norm,output_sha256=digest))
    assert next(lines,None) is None
    return records


def main(lib,traces_only,fused):
    OUT.mkdir(exist_ok=True,parents=True)
    with (ASIC/'rtl_pair.csv').open() as f:
        pair={r['source']:r for r in csv.DictReader(f)}
    with (BASE/'cached/paired.csv').open() as f:
        hashes={r['case']:r['state_sha256'] for r in csv.DictReader(f)
                if r['design']=='b4' and r['relay']=='sram'}
    records=[]
    summary=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        define=work/'mode.sv'
        define.write_text("`define DUAL_FUSED\n" if fused else "\n")
        sources=['cluster_fused_pe.v','dual_fused.v'] if fused else ['cached_pe.v','cached_dual.v']
        cmd,env=build(work,lib,'tb_cached_dual',['sram_model.sv',*PE,*sources,str(define),'tb_cached_dual.sv'])
        for source in ('baseline','reuse'):
            ref=pair[source]
            assert int(ref['tokens'])==8 and int(ref['window_start'])==2040 and int(ref['head'])==0
            row=dict(source=source,window_start=2040,tokens=8,head=0,output_sha256=ref['output_sha256'])
            for serial in (False,True):
                [r]=exercise(work,cmd,env,[(source,0,0)],serial,True,fused)
                assert r['output_sha256']==ref['output_sha256']
                name=r['design']
                row[name+'_cycles']=r['cycles']
                row[name+'_error']=r['normalized_error']
                dest=ASIC/f'{name}_{source}.vcd'
                wave=(work/'dual.vcd').read_bytes()
                if not dest.exists() or dest.read_bytes().split(b'$version',1)[1]!=wave.split(b'$version',1)[1]:
                    dest.write_bytes(wave)
                print(name,source,r['cycles'],'max abs normalized',r['normalized_error'],flush=True)
                records.append(r)
            summary.append(row)
        save(ASIC/('rtl_dual_fused.csv' if fused else 'rtl_dual.csv'),summary)
        if traces_only:
            return
        for shared in (1,2):
            rows=exercise(work,cmd,env,[(s,0,0) for s in ('baseline','reuse')],fused=fused,shared=shared)
            for r in rows:
                assert r['output_sha256']==pair[r['source']]['output_sha256']
            records.extend(rows)
        jobs=[('random',1,a) for a in (1,2,3)]
        jobs+=[('random',s,0) for s in range(5)]+[('late',0,0),('tie',2,0)]
        for serial in (False,True):
            rows=exercise(work,cmd,env,jobs,serial,fused=fused)
            for r in rows:
                assert r['output_sha256']==hashes[r['source']]
            records.extend(rows)
            print(rows[0]['design'],'passed',len(rows),'synthetic checks and 3 aborts',flush=True)
    save(OUT/('dual_rtl_fused.csv' if fused else 'dual_rtl.csv'),records)
    print('PASS',len(records),'completed traces, all raw outputs matched, max abs normalized',
          max(r['normalized_error'] for r in records))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows-library',type=Path)
    p.add_argument('--traces-only',action='store_true')
    p.add_argument('--fused',action='store_true')
    args=p.parse_args()
    main(args.windows_library,args.traces_only,args.fused)
