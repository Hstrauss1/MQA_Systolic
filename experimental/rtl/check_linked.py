"""End-to-end causal MQA on the connected RTL, with and without stalls."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_icarus import HERE, run, standalone

OUT=HERE.parents[1]/'results/linked'
CONFIGS={'l2':(2,2,3),'l4':(4,2,3),'l8':(8,2,3),'l16':(16,2,3),
         'h4':(4,4,4),'h8':(8,4,4),'i4':(4,2,3),'i8':(8,2,3),
         'g4':(4,2,3),'g8':(8,2,3)}


def pack(v):
    return v.tobytes()[::-1].hex()


def unpack(s):
    return np.frombuffer(bytes.fromhex(s)[::-1],dtype='<f4')


def exercise(work,command,env,mode,n,stall,case,port=None):
    w,h,c=CONFIGS[mode]
    b=128//w
    rng=np.random.default_rng(212+n)
    q=rng.normal(size=(n,h,128)).astype('<f2')
    k,v=rng.normal(size=(2,n,128)).astype('<f2')
    if case=='tie':
        k.fill(0)
    elif case=='late':
        q[:,0].fill(1)
        k[-1].fill(8)
    with (work/'linked.in').open('w') as f:
        print(n,stall,file=f)
        for i in range(n):
            for offset in range(0,128,w):
                sl=slice(offset,offset+w)
                print(pack(k[i,sl]),pack(v[i,sl]),pack(q[i,:,sl]),file=f)
    proc=subprocess.run(command,cwd=work,env=env,text=True,stdout=subprocess.PIPE,timeout=300)
    if proc.returncode or 'PASS' not in proc.stdout:
        raise ValueError((mode,n,case,stall,proc.stdout))
    raw=(work/'linked.out').read_text().splitlines()
    lines=iter(raw)
    score=np.einsum('thd,kd->thk',q.astype('f8'),k.astype('f8'))/np.sqrt(128)
    p=port or 2*w
    ii=15+b*((w+p-1)//p)+w-1+3+(b-1)*max(2,(2*w+p-1)//p)
    payload=[]
    cycles=load=slots=0
    max_error=0.
    for base in range(0,n,c):
        for i in range(base,n):
            fields=next(lines).split()
            assert fields[:3]==['R',str(base),str(i)] and len(fields)==5+b
            payload.append(fields)
            maximum,denom=map(unpack,fields[3:5])
            u=np.stack([unpack(s).reshape(h,w) for s in fields[5:]],axis=1).reshape(h,128)
            stop=min(base+c,i+1)
            logits=score[i,:,:stop]
            top=logits.max(axis=1)
            weights=np.exp(logits-top[:,None])
            numerator=weights@v[:stop].astype('f8')
            d=weights.sum(axis=1)
            for actual,ref in ((maximum,top),(denom,d),(u,numerator)):
                np.testing.assert_allclose(actual,ref,rtol=2e-5,atol=3e-5)
            normalized=u.astype('f8')/denom[:,None]
            golden=numerator/d[:,None]
            max_error=max(max_error,float(np.max(np.abs(normalized-golden))))
            np.testing.assert_allclose(normalized,golden,rtol=1e-5,atol=5e-6)
        fields=next(lines).split()
        assert fields[:2]==['T',str(base)]
        kv,elapsed=map(int,fields[2:])
        assert kv==min(n-base,c)*b
        nslots=n-base+c-1
        if not stall:
            assert elapsed==ii*nslots,(elapsed,ii,nslots)
        else:
            assert elapsed>ii*nslots
        load+=kv
        cycles+=elapsed
        slots+=nslots
    assert next(lines,None) is None and load==n*b
    return payload,dict(design=mode,lanes=w,heads=h,cols=c,tokens=n,case=case,stalls=stall,
                       passes=(n+c-1)//c,head_states=len(payload)*h,
                       active_head_keys=h*n*(n+1)//2,slots=slots,interval=ii,
                       compute_cycles=cycles,load_cycles=load,cycles=cycles+load,
                       max_abs_normalized=max_error,
                       payload_sha256=hashlib.sha256(str(payload).encode()).hexdigest())


def test(mode,lib,ports=False):
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        target=work/'linked.vvp'
        sources=['fp32_math.v','fp32_exp.v','fp32_exp_pipe.v','attention_pe.v',
                 'linked_pe.v','linked_array.v','tb_linked_array.sv']
        top='tb_'+mode
        if lib:
            vvp,env=standalone(lib.resolve(),work,target,top,sources)
        else:
            run('iverilog','-g2012','-s',top,'-o',target,*sources)
            vvp,env='vvp',None
        _,_,c=CONFIGS[mode]
        rows=[]
        if ports:
            for p in (16,8,4,2,1):
                res,row=exercise(work,[vvp,target,f'+PORT={p}'],env,mode,c+2,0,'random',p)
                if p==16:
                    baseline=res
                else:
                    assert res==baseline
                rows.append(dict(words_per_head=p,**row))
            print('PASS',mode,'port intervals',[r['interval'] for r in rows],flush=True)
            return rows
        for n,case in [(1,'single'),(c,'random'),(c+1,'tie'),(2*c,'late'),(3*c+2,'random')]:
            control=None
            for stall in (0,1):
                res,row=exercise(work,[vvp,target],env,mode,n,stall,case)
                if stall:
                    assert res==control
                else:
                    control=res
                rows.append(row)
        print('PASS',mode,'states',sum(r['head_states'] for r in rows),
              'error',max(r['max_abs_normalized'] for r in rows),flush=True)
        return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--windows-library',type=Path)
    cli.add_argument('--design',nargs='+',choices=CONFIGS,default=[k for k in CONFIGS if k[0] in 'lh'])
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--isolation',action='store_true')
    mode.add_argument('--gating',action='store_true')
    mode.add_argument('--ports',action='store_true')
    cli.add_argument('--jobs',type=int,default=2)
    args=cli.parse_args()
    if args.isolation:
        args.design=['l4','i4','l8','i8']
    if args.gating:
        args.design=['g4','g8']
    if args.ports:
        args.design=['l4','l8']
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows=[r for part in pool.map(lambda k:test(k,args.windows_library,args.ports),args.design)
              for r in part]
    if args.isolation:
        pairs={}
        for r in rows:
            key=(r['lanes'],r['case'],r['tokens'],r['stalls'])
            signature=(r['payload_sha256'],r['cycles'])
            assert pairs.setdefault(key,signature)==signature
        assert len(pairs)*2==len(rows)
    if args.gating:
        with (OUT/'isolation.csv').open(newline='') as f:
            refs={(r['design'][1:],r['tokens'],r['stalls']): r for r in csv.DictReader(f)
                  if r['design'].startswith('l')}
        for r in rows:
            ref=refs[str(r['lanes']),str(r['tokens']),str(r['stalls'])]
            assert ref['payload_sha256']==r['payload_sha256'] and int(ref['cycles'])==r['cycles']
    name='gating.csv' if args.gating else 'isolation.csv' if args.isolation else 'numerics.csv'
    if args.ports:
        name='ports.csv'
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
