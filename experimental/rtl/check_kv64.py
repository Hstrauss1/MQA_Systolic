"""Differential replay of the report's multi-head KV-stationary architecture."""
import argparse
import csv
import hashlib
import decimal
from functools import lru_cache
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from check_cached import build

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'results'/'kv_stationary'
D = 128
FILES = ['kv64_cell.sv','kv64_array.sv','tb_kv64.sv']


def vectors(h, t, case):
    rng = np.random.default_rng(5917+t)
    q = rng.normal(0, .35, (h, t, D))
    k, v = rng.normal(0, .35, (2, t, D))
    if case == 'tie':
        k.fill(0.)
        v = rng.integers(-16, 16, (t,D)).astype(float)
    if case == 'jump':
        q.fill(1.)
        k.fill(0.)
        k[:,0] = -800.
        k[t//2:,0] = 100.
        k[-1,0] = 1000.
    if case == 'masked':
        k[-1] *= 100.
        v[-1] *= 1000.
    if case == 'heads':
        q.fill(0.)
        for i in range(h):
            q[i,:,i] = 1.
            k[:,i] = np.arange(t)==i
    return q, k, v


def packet(values):
    return struct.pack('<%dd'%len(values), *values)


@lru_cache(maxsize=16384)
def oracle_exp(x):
    with decimal.localcontext() as ctx:
        ctx.prec=85
        return float(decimal.Decimal.from_float(x).exp())


def reference(q, k, v, causal, decode):
    """Serial scalar FP64 in increasing element and absolute key order.
    Use separate operations. Never normalize or recombine partial results.
    """
    dots, states, outputs = {}, {}, {}
    H,T,_ = q.shape
    Q,K,V = q.tolist(), k.tolist(), v.tolist()
    for h in range(H):
        for i in range(T-1 if decode else 0, T):
            peak = -math.inf
            den = 0.
            acc = [0.]*D
            for j in range(T):
                x = 0.
                for a,b in zip(Q[h][i], K[j]):
                    x += a*b
                dots[h,i,j] = packet([x])
                if j <= i or not causal:
                    new = max(peak,x)
                    old = oracle_exp(peak-new)
                    add = oracle_exp(x-new)
                    den = den*old+add
                    acc = [z*old+a*add for z,a in zip(acc, V[j])]
                    peak = new
                states[h,i,j] = packet([peak,den,*acc])
            outputs[h,i] = packet([z/den for z in acc])
    # Deliberately different order for a second, independent accuracy check.
    scores = q @ k.T
    if causal:
        scores[:,np.triu_indices(T,1)[0],np.triu_indices(T,1)[1]] = -np.inf
    weights = np.exp(scores-scores.max(axis=2,keepdims=True))
    dense = (weights/weights.sum(axis=2,keepdims=True)) @ v
    err = max(np.max(np.abs(np.frombuffer(buf,dtype='<f8')-dense[h,i])) for (h,i),buf in outputs.items())
    scale = np.max(np.abs(v))
    assert err <= 5e-13*max(1.,scale), err
    return dots,states,outputs,err


def compile_sim(work, lib, h,c,p,l,u,hop=1):
    indicator = work/'defs.sv'
    indicator.write_text(''.join(f'`define K{k} {v}\n' for k,v in zip('HCPLU',(h,c,p,l,u)))+
                         f'`define KSTEP {hop}\n')
    return build(work,lib,'tb_kv64',[str(indicator),*FILES])


def replay(work,sim,data,causal,decode,pauses,detail,repeats):
    q,k,v = data
    for name,array in (('q',q),('k',k),('v',v)):
        (work/f'{name}.hex').write_text(''.join(f'{x:016x}\n' for x in array.view('u8').flat))
    cmd,env = sim
    args = [f'+{a}={int(b)}' for a,b in zip(('causal','decode','pauses','detail','repeats'),
                                               (causal,decode,pauses,detail,repeats))]
    run = subprocess.run([*cmd,*args],cwd=work,env=env,capture_output=True,text=True,timeout=240)
    if run.returncode:
        raise RuntimeError(run.stdout[-800:]+run.stderr[-800:])
    return (work/'events.txt').read_text().splitlines()


def check_word(key,raw,want):
    if 'x' in raw or 'z' in raw:
        raise AssertionError(('unknown output',key,raw[-64:]))
    got = bytes.fromhex(raw)[::-1]
    if got != want:
        mismatch = next(i//8 for i,(a,b) in enumerate(zip(got,want)) if a!=b)
        a,b = (np.frombuffer(x,dtype='<f8')[mismatch] for x in (got,want))
        raise AssertionError((key,mismatch,float(a),float(b),float(a).hex(),float(b).hex()))


def audit(lines,data,ref,c,p,l,u,causal,decode,pauses,detail,hop):
    h,t,_ = data[0].shape
    dots,states,outputs,err = ref
    events = {k:{} for k in 'KQDSEIO'}
    for line in lines:
        op,*fields = line.split()
        if op=='F':
            cycles,wall = map(int,fields)
            continue
        tick = int(fields[0])
        if op=='K':
            key = tuple(map(int,fields[1:]))
        elif op=='Q':
            b,i,lane = map(int,fields[1:])
            key = (b,i)
            assert lane==(i-(t-1 if decode else b if causal else 0))%l
        else:
            r,i,j = map(int,fields[1:4])
            key = (r,i,j)
            if op=='D':
                want = dots[key]
            elif op=='S':
                want = states[key]
            elif op=='I':
                want = states[r,i,j-1] if j else bytes(8*(D+2))
            elif op=='E':
                want = states[r,i,j+c-1]
            elif op=='O':
                assert j==(i//c)*c if causal else j==t-c
                want = outputs[r,i]
                key = (r,i)
            check_word((op,key,tick),fields[4],want)
        assert key not in events[op],(op,key)
        events[op][key] = tick
    K,Q,A,B,I,E,O = [events[op] for op in 'KQDSIEO']
    assert wall>cycles if pauses else wall==cycles
    assert set(K)=={(b,x) for b in range(0,t,c) for x in range(D)}
    assert set(Q)=={(b,i) for b in range(0,t,c) for i in range(t-1 if decode else b if causal else 0,t)}
    assert set(I)==set(E)=={(r,i,b) for r in range(h) for b,i in Q}
    assert set(O)==set(outputs)
    assert len(A)==len(B)==(len(Q)*c*h if detail else 0)
    for (r,i,b),start in I.items():
        assert start==Q[b,i]+D+r
        assert E[r,i,b]==start+c*u
        if b:
            assert E[r,i,b-c]<start
        if detail:
            for j in range(c):
                assert A[r,i,b+j]==start+j*hop
                assert B[r,i,b+j]==start+(j+1)*u
    for b in range(0,t,c):
        starts=[tick for (bb,i),tick in Q.items() if bb==b]
        assert all(y-x==math.ceil(D/l) for x,y in zip(starts,starts[1:]))
        assert max(K[b,x] for x in range(D)) < min(starts)
        if b:
            assert K[b,0]>max(val for (r,i,k),val in E.items() if k==b-c)
    assert cycles==max(O.values())+1
    digest = hashlib.sha256(b''.join(outputs[key] for key in sorted(O))).hexdigest()
    stats = dict(cycles=cycles,wall=wall,kv_vectors=len(K)*c//D,queries=len(Q)*h,
                 restores=sum(b!=0 for r,i,b in I),scores=len(A),states=len(B),
                 masked=sum(i<j and causal for r,i,j in B),output_words=len(O)*D,
                 max_dense_abs_error=float(err),output_sha256=digest)
    return stats,events


def run_case(work,sim,case='random',causal=True,decode=False,pauses=False,
             detail=True,repeats=1,shape=(4,16,2,4,7),hop=1):
    h,c,p,l,u = shape
    data = vectors(h,c*p,case)
    ref = reference(*data,causal,decode)
    lines = replay(work,sim,data,causal,decode,pauses,detail,repeats)
    rows=[]
    begin=0
    for end,line in enumerate(lines):
        if line.startswith('F '):
            stats,events=audit(lines[begin:end+1],data,ref,c,p,l,u,causal,decode,pauses,detail,hop)
            begin=end+1
            rows.append(dict(case=case,causal=int(causal),decode=int(decode),pauses=int(pauses),
                             iteration=len(rows),heads=h,cols=c,passes=p,lmc=l,upper=u,**stats))
    assert begin==len(lines) and len(rows)==repeats
    return rows,events


def save(name,rows):
    RESULTS.mkdir(exist_ok=True,parents=True)
    with (RESULTS/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--aligned',action='store_true')
    args=parser.parse_args()
    hop=7 if args.aligned else 1
    trials=[('random',1,0,0,1),('random',1,0,1,2),('tie',1,0,0,1),('jump',1,0,1,1),
            ('heads',1,0,0,1),('masked',1,0,0,1),('random',0,0,0,1),('random',1,1,0,1)]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        sim=compile_sim(work,args.windows_library,4,16,2,4,7,hop)
        all_rows=[]
        for case,causal,decode,pauses,n in trials:
            rows,_=run_case(work,sim,case,causal,decode,pauses,repeats=n,hop=hop)
            all_rows.extend(rows)
            print('PASS',case,causal,decode,pauses,n,rows[0],flush=True)
            if args.quick:
                return
    assert len({r['output_sha256'] for r in all_rows[:3]})==1
    save('aligned.csv' if args.aligned else 'verification.csv',all_rows)


if __name__=='__main__':
    main()
