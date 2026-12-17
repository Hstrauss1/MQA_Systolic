"""Simulate all query groups of each prompt and compare every returned row."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from check_cached import build,pack,state,check_numeric
from check_wave_control import inputs,OUT
from check_paged_wave import RTL

SOURCES={'paged_overlap':RTL+['paged_overlap.v'],
         'paged_wave':RTL,
         'expanded_cache':'sram_model.sv fp32_math.v fp32_exp_pipe.v attention_pe.v expanded_cache.v'.split()}
BUDGET={'paged_overlap':(1409,1024),'paged_wave':(1409,1432),'expanded_cache':(2688,3680)}


def run(work,sim,name,source,n,stress,capture):
    groups=(n+7)//8
    tail=8*groups-n
    q,k,v=inputs(n,1,source)
    q=np.pad(q,((0,tail),(0,0),(0,0)))
    k,v=(np.pad(x,((0,tail),(0,0))) for x in (k,v))
    with (work/'sequence.in').open('w') as f:
        print(groups,stress,file=f)
        for a,b,c in zip(*(x.reshape(-1,4) for x in (k,v,q))):
            print(pack(a),pack(b),pack(c),file=f)
    command,env=sim
    res=subprocess.run([*command,*(['+vcd'] if capture else [])],cwd=work,env=env,
                       text=True,capture_output=True,timeout=900)
    if res.returncode or 'PASS' not in res.stdout:
        raise RuntimeError((name,source,n,res.stdout[-1000:],res.stderr[-1000:]))
    rows=[s.split() for s in (work/'sequence.out').read_text().splitlines()]
    records=[line for line in rows if line[0]=='O']
    assert [int(line[1]) for line in records]==list(range(264*groups))
    words=np.stack([state([*records[i][2:4],*[x[4] for x in records[i+1:i+33]]],1,4)
                    for i in range(0,len(records),33)])
    lanes=4 if name=='expanded_cache' else 1
    raw,norm=check_numeric(words,q,k,v,lanes)
    commands=[(int(line[1]),int(line[2])) for line in rows if line[0]=='C']
    assert [p for p,t in commands]==list(range(1,groups+1))
    cycles,kv,query,out,pauses=map(int,rows[-1][1:])
    assert (kv,query,out)==(256*groups*(groups+1)//2,256*groups,264*groups)
    assert cycles==commands[-1][1] and bool(pauses)==bool(stress)
    b,s=BUDGET[name]
    for p,t in commands:
        ideal=b*p+s*p*(p-1)//2
        assert t>ideal if stress else t==ideal
    if capture:
        assert (source,n,stress)==('reuse',24,0)
        dest=OUT.parent/'asic'
        dest.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(work/'prefill.vcd',dest/(name+'_prefill.vcd'))
        def sha(*a):
            return hashlib.sha256(b''.join(x.tobytes() for x in a)).hexdigest()
        keys=np.concatenate([k[:p*8] for p in (1,2,3)])
        vals=np.concatenate([v[:p*8] for p in (1,2,3)])
        starts=[0,*[t for p,t in commands[:-1]]]
        ref=dict(source=source,pages=6,kv_tokens=48,tokens=24,heads=1,stalls=0,
                 cycles=cycles,kv_cycles=kv,q_cycles=query,output_cycles=out,
                 command_starts=' '.join(map(str,starts)),last_output=cycles-1,
                 input_sha256=sha(q,keys,vals),output_sha256=sha(words.astype('<f4')))
        ref[name+'_cycles']=cycles
        for i in range(3):
            rows=slice(8*i,8*i+8)
            ref[f'command{i+1}_input_sha256']=sha(q[rows],k[:rows.stop],v[:rows.stop])
            ref[f'command{i+1}_output_sha256']=sha(words[rows].astype('<f4'))
        with (dest/(name+'_prefill_reference.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(ref),lineterminator='\n')
            writer.writeheader()
            writer.writerow(ref)
    print('PASS',name,source,n,stress,cycles,norm,flush=True)
    return dict(design=name,source=source,tokens=n,pad=tail,commands=groups,
                abort_and_stall=stress,cycles=cycles,command_finishes=' '.join(str(t) for p,t in commands),
                kv_beats=kv,q_beats=query,out_beats=out,paused_link_cycles=pauses,
                checked_fp32_words=words.size,max_abs_raw=raw,max_abs_error=norm,
                output_sha256=hashlib.sha256(words[:n].astype('<f4').tobytes()).hexdigest())


def main(lib,capture_only,keep_vcd):
    real=(OUT.parent/'activations/source/baseline.npz').is_file()
    jobs=[('baseline',24,0),('reuse',24,0)] if real else [('tie',24,0)]
    jobs+=[('random',19,0),('random',19,1)]
    if capture_only:
        assert real and not keep_vcd
        jobs=[('reuse',24,0)]
    rows=[]
    seen={}
    for name,sources in SOURCES.items():
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            top=work/'define.v'
            top.write_text('`define PAGE_TOP '+name+'\n')
            sim=build(work,lib,'tb_page_sequence',[str(top),*sources,'tb_page_sequence.sv'])
            for job in jobs:
                r=run(work,sim,name,*job,job[0]=='reuse' and not keep_vcd)
                key=name=='expanded_cache',r['source'],r['tokens']
                assert seen.setdefault(key,r['output_sha256'])==r['output_sha256']
                rows.append(r)
    if capture_only:
        return
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/('page_sequence.csv' if real else 'page_sequence_synthetic.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--windows-library',type=Path)
    ap.add_argument('--capture-only',action='store_true')
    ap.add_argument('--keep-vcd',action='store_true')
    args=ap.parse_args()
    main(args.windows_library,args.capture_only,args.keep_vcd)
