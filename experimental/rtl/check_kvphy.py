"""Verify the scaled KV-stationary physical tile. Keep numerical and cycle evidence."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from check_cached import build
from check_long_accuracy import fixed_exp, recurrence

SOURCES = ['sram_model.sv','fp32_math.v','fp32_exp_pipe.v','score_vpu.v','kvphy.v','tb_kvphy.sv']


def vectors(case):
    rng = np.random.default_rng(5917+4)
    q = rng.normal(0,.35,(2,4,128)).astype('<f2')
    k,v = rng.normal(0,.35,(2,4,128)).astype('<f2')
    if case == 'ties':
        k.fill(0.)
        v[:,0] = [2**-24,-2**-24,2**-14,0.]
    elif case == 'jump':
        q.fill(1.)
        k.fill(0.)
        k[:,0] = [-90.,-90.,50.,210.]
    elif case == 'masked':
        k[-1] *= 32
        v[-1] *= 32
    return q,k,v


def expected(data, causal):
    q,k,v = data
    scores = np.zeros((2,4,4),dtype='<f4')
    for i in range(128):
        scores += q[:,:,i,None].astype('<f4') * k[None,None,:,i].astype('<f4')
    states = np.empty((2,4,4,130),dtype='<f4')
    for h in range(2):
        for i in range(4):
            s = scores[h,i]
            high = np.maximum.accumulate(s)
            prev = np.r_[s[:1],high[:-1]]
            factors = fixed_exp(np.minimum(s,prev)-high)
            states[h,i,:,0] = high
            states[h,i,:,1:] = recurrence(v,s>prev,factors,np.float32)
            if causal:
                states[h,i,i+1:] = states[h,i,i]
    # Dense reference on the same quantized operands, without the LUT.
    dense = q.astype('f8') @ k.astype('f8').T
    if causal:
        row,col=np.triu_indices(4,1)
        dense[:,row,col]=-np.inf
    weights = np.exp(dense-dense.max(axis=-1,keepdims=True))
    output = (weights/weights.sum(axis=-1,keepdims=True)) @ v.astype('f8')
    return scores,states,output


def unpack(hexstr,shape):
    return np.frombuffer(bytes.fromhex(hexstr)[::-1],'<f4').reshape(shape)


def compare(tag,actual,ref):
    if actual.tobytes()!=ref.tobytes():
        raise AssertionError((tag,actual,ref))


def audit(lines,data,case,causal,decode):
    scores,states,output = expected(data,causal)
    signals = {x:{} for x in 'KQASO'}
    got = np.zeros((2,4,130),dtype='<f4')
    for line in lines:
        op,cycle,*fields = line.split()
        if op=='F':
            total = int(cycle)
            continue
        p,x=map(int,fields[:2])
        if op=='K':
            tag=(p,x)
        elif op=='Q':
            tag=(p,x,int(fields[2]))
        elif op=='A':
            tag=(p,x)
            words=np.array([int(w,16) for w in fields[2:]],dtype='<u4').view('<f4').reshape(2,2)
            compare((op,*tag),words,scores[:,x,p*2:p*2+2])
        elif op in 'SO':
            j=int(fields[2])
            tag=(p,x,j)
            reference=states[:,x,2*p+1]
            peak,den,nums=unpack(fields[3],2),unpack(fields[4],2),unpack(fields[5],(2,4))
            compare((op,*tag,'m'),peak,reference[:,0])
            compare((op,*tag,'l'),den,reference[:,1])
            compare((op,*tag,'u'),nums,reference[:,2+4*j:6+4*j])
            if op=='O':
                got[:,x,0]=peak
                got[:,x,1]=den
                got[:,x,2+4*j:6+4*j]=nums
        else:
            raise AssertionError(line)
        assert tag not in signals[op],line
        signals[op][tag]=int(cycle)
    K,Q,A,S,O = (signals[x] for x in 'KQASO')
    active = {(p,x) for p in (0,1) for x in range(3 if decode else 2*p if causal else 0,4)}
    saved = {(p,x) for p,x in active if p==0 and (not causal or x>=2)}
    assert set(K)=={(p,i) for p in (0,1) for i in range(32)}
    assert set(A)==active
    assert set(S)=={(p,x,j) for p,x in saved for j in range(32)}
    assert set(O)=={(p,x,j) for p,x in active-saved for j in range(32)}
    assert set(Q)=={(p,x,i) for p,x in active for i in range(128)}
    for p,x,i in Q:
        first=3 if decode else p*2 if causal else 0
        assert Q[p,x,i]==K[p,0]+33+(x-first)*32+i
    assert K[0,0]==0 and K[1,0]==max(S.values())+1
    assert max(O.values())+1==total
    # Disjoint critical-path intervals from DUT handshakes. Every first
    # launch pays the full lower fill. Subsequent dots arrive while the
    # upper PEs are busy. The final beat of each pass ends that pass.
    startup=0
    bypass_cycles=0
    paired_cycles=0
    for p in (0,1):
        for i in range(32):
            assert K[p,i]==K[p,0]+i
        first=min(x for b,x in A if b==p)
        fill=A[p,first]-K[p,0]
        assert fill==164 and A[p,first]==Q[p,first,127]+4
        startup+=fill
        for x in range(first,4):
            end=(K[1,0] if p==0 else total) if x==3 else A[p,x+1]
            duration=end-A[p,x]
            if causal and x==2*p:
                assert duration==80
                bypass_cycles+=duration
            else:
                assert duration==94-(x==3)
                paired_cycles+=duration
    assert startup+bypass_cycles+paired_cycles==total
    ids = [3] if decode else range(4)
    rows=got[:,ids,:]
    vals=rows[:,:,2:].astype('f8')/rows[:,:,1:2].astype('f8')
    np.testing.assert_allclose(vals,output[:,ids,:],rtol=1e-5,atol=5e-6)
    return dict(case=case,causal=int(causal),decode=int(decode),cycles=total,
                pass0=K[1,0],pass1=total-K[1,0],kv_pairs=len(K)//16,
                startup=startup,bypass_cycles=bypass_cycles,paired_cycles=paired_cycles,
                launches='|'.join(str(A[key]) for key in sorted(A)),
                head_queries=len(active)*2,scores=len(A)*4,restores=len(saved)*2,
                state_words=rows.size,max_error=float(np.max(np.abs(vals-output[:,ids,:]))),
                input_sha256=hashlib.sha256(b''.join(a.tobytes() for a in data)).hexdigest(),
                state_sha256=hashlib.sha256(rows.tobytes()).hexdigest())


def exercise(work,sim,case,causal,decode,dest=None):
    cmd,env = sim
    data = vectors(case)
    for name,array in zip('qkv',data):
        (work/f'{name}.hex').write_text(''.join(f'{int(x):04x}\n' for x in array.view('<u2').flat))
    args = [*cmd,f'+causal={causal}',f'+decode={decode}']
    if dest is not None:
        args.append('+vcd')
    job = subprocess.run(args,cwd=work,env=env,text=True,capture_output=True,timeout=240)
    if job.returncode:
        raise RuntimeError(job.stdout+job.stderr)
    results = audit((work/'events.txt').read_text().splitlines(),data,case,causal,decode)
    if dest is not None:
        dest.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(work/'ports.vcd',dest/'ports.vcd')
        (dest/'cycles.txt').write_text(str(results['cycles'])+'\n')
    print('PASS',results,flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--vcd-dir','--trace',type=Path)
    parser.add_argument('--csv',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sim = build(work,args.windows_library,'tb_kvphy',SOURCES)
        rows=[exercise(work,sim,'random',1,0,args.vcd_dir)]
        if args.vcd_dir is None:
            for case,c,d in [('random',0,0),('random',1,1),('ties',1,0),
                             ('jump',1,0),('masked',1,0)]:
                rows.append(exercise(work,sim,case,c,d))
    if args.csv:
        args.csv.parent.mkdir(exist_ok=True,parents=True)
        with args.csv.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
