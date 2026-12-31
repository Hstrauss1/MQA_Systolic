"""Audit kvfast at the original kvphy precision, including both independent fills."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from check_cached import build
from check_kvphy import SOURCES as ORIGINAL, compare, expected, unpack, vectors

SOURCES = ORIGINAL[:-1]+['kvfast_vpu.v','kvfast.v','tb_kvfast.sv']
MODES = dict(causal=(1,0),dense=(0,0),decode=(1,1))
CASES = [('random',*args) for args in MODES.values()]+[(name,1,0) for name in ('ties','jump','masked')]


def audit(lines,data,case,causal,decode,fast,overlap):
    scores,states,output = expected(data,causal)
    signals = {x:{} for x in 'KVQABLSO'}
    got = np.zeros((2,4,130),dtype='<f4')
    right = []
    total = None
    for line in lines:
        op,cycle,*fields = line.split()
        t=int(cycle)
        if op=='F':
            total=t
            continue
        p,x=map(int,fields[:2])
        tag=(p,x)
        if op=='R':
            right.append((t,p,x))
            continue
        if op in 'QLSO':
            j=int(fields[2])
            tag=(p,x,j)
        if op=='A':
            words=np.array([int(w,16) for w in fields[2:]],dtype='<u4').view('<f4').reshape(2,2)
            compare((op,*tag),words,scores[:,x,p*2:p*2+2])
        if op in 'SO':
            reference=states[:,x,2*p+1]
            peak,den,nums=unpack(fields[3],2),unpack(fields[4],2),unpack(fields[5],(2,4))
            compare((op,*tag,'m'),peak,reference[:,0])
            compare((op,*tag,'l'),den,reference[:,1])
            compare((op,*tag,'u'),nums,reference[:,2+4*j:6+4*j])
            if op=='O':
                got[:,x,0]=peak
                got[:,x,1]=den
                got[:,x,2+4*j:6+4*j]=nums
        assert tag not in signals[op],line
        signals[op][tag]=t

    K,V,Q,A,B,L,S,O = (signals[x] for x in 'KVQABLSO')
    first = [3 if decode else 2*p if causal else 0 for p in (0,1)]
    active = {(p,x) for p in (0,1) for x in range(first[p],4)}
    saved = {(0,x) for x in range(first[1],4)}
    masked = {(p,x) for p,x in active if causal and x==2*p}
    assert set(K)==set(V)=={(p,i) for p in (0,1) for i in range(32)}
    assert set(A)==active
    assert set(B)==(active if fast else active-masked)
    assert set(S)=={(p,x,j) for p,x in saved for j in range(32)}
    assert set(O)=={(p,x,j) for p,x in active-saved for j in range(32)}
    assert set(L)==set(S)|set(O)
    assert set(Q)=={(p,x,i) for p,x in active for i in range(128)}
    assert K[0,0]==V[0,0]==0
    assert max(O.values())+1==total
    assert not (set(K.values()) & set(V.values()) & set(Q.values())), '256-bit link exceeded'
    end=[max(S.values())+1,total]
    q_start=[Q[p,first[p],0] for p in (0,1)]

    # Each K read follows one Q at the left and one clock later at
    # the right. Every old K and V read must precede the next installation.
    last_k=max(t for (p,x,i),t in Q.items() if not p)+1
    last_v=max(t for t,p,_ in right if not p)
    assert K[1,0]==(last_k+1 if overlap else end[0])
    assert V[1,0]==(last_v+1 if overlap else end[0])
    assert q_start[0]==33
    if fast or decode or not overlap:
        assert q_start[1]==K[1,0]+33
    else:
        assert min(t for (p,x,j),t in L.items() if p)==V[1,31]+2

    # Disjoint intervals: start-up counts only the exposed wait between
    # retiring the previous pass and launching the first new upper PE.
    startup=bypass_cycles=paired_cycles=0
    reads=[]
    for p in (0,1):
        for bank in K,V:
            for i in range(32):
                assert bank[p,i]==bank[p,0]+i
        assert q_start[p] > K[p,31]+1  # includes the registered south write
        assert min(t for (b,x,j),t in L.items() if b==p)>V[p,31]+1
        assert A[p,first[p]]==q_start[p]+131
        startup+=A[p,first[p]]-(end[0] if p else 0)
        for x in range(first[p],4):
            t=A[p,x]
            mask=(p,x) in masked
            if (p,x) in B:
                assert B[p,x]==t+(9 if fast else 11)
            for i in range(128):
                assert Q[p,x,i]==q_start[p]+32*(x-first[p])+i
            assert t>=Q[p,x,127]+4
            if p:
                assert S[0,x,31]<t, 'State not saved before upper PE0'
                assert A[0,x]<Q[1,x,0] and B[0,x]<Q[1,x,0]+1, 'Live score overwritten'
            for j in range(32):
                step=j if fast else 2*j
                assert L[p,x,j]==t+(14 if fast else 12 if mask else 23)+step
                if not mask:
                    reads.append((L[p,x,j]+3,p,j))
                tail=S if (p,x) in saved else O
                assert tail[p,x,j]==t+(21 if fast else 16 if mask else 30)+step
            duration=(end[p] if x==3 else A[p,x+1])-t
            if fast:
                assert duration==(53 if x==3 else 32)
            else:
                assert duration==(80 if mask else 94-(x==3))
            if mask:
                bypass_cycles+=duration
            else:
                paired_cycles+=duration
    assert reads==right
    assert startup+bypass_cycles+paired_cycles==total
    ids = [3] if decode else range(4)
    rows=got[:,ids,:]
    vals=rows[:,:,2:].astype('f8')/rows[:, :,1:2].astype('f8')
    np.testing.assert_allclose(vals,output[:,ids,:],rtol=1e-5,atol=5e-6)
    return dict(case=case,causal=int(causal),decode=int(decode),cycles=total,
                pass0=end[0],pass1=total-end[0],kv_pairs=len(K)//16,
                startup=startup,bypass_cycles=bypass_cycles,paired_cycles=paired_cycles,
                launches='|'.join(str(A[key]) for key in sorted(A)),
                head_queries=len(active)*2,scores=len(A)*4,restores=len(saved)*2,
                state_words=rows.size,max_error=float(np.max(np.abs(vals-output[:,ids,:]))),
                input_sha256=hashlib.sha256(b''.join(a.tobytes() for a in data)).hexdigest(),
                state_sha256=hashlib.sha256(rows.tobytes()).hexdigest())


def exercise(work,sim,case,causal,decode,fast,overlap,dest=None):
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
    results = audit((work/'events.txt').read_text().splitlines(),data,case,causal,decode,fast,overlap)
    if dest is not None:
        dest.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(work/'ports.vcd',dest/'ports.vcd')
        (dest/'cycles.txt').write_text(str(results['cycles'])+'\n')
    print(f'PASS FAST={fast} OVERLAP={overlap}',results,flush=True)
    return results


def write_csv(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--vcd-dir','--trace',type=Path)
    parser.add_argument('--vcd-mode',choices=MODES,default='causal')
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--ablations-csv',type=Path,help='Additionally exercise all four RTL combinations')
    args=parser.parse_args()
    if args.ablations_csv and args.vcd_dir:
        parser.error('Use a separate run for the single-transaction trace.')
    cases=CASES if not args.vcd_dir else [('random',*MODES[args.vcd_mode])]
    ablations=[]
    configs=[(0,0),(0,1),(1,0),(1,1)] if args.ablations_csv else [(1,1)]
    for fast,overlap in configs:
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            if fast and overlap:
                sim=build(work,args.windows_library,'tb_kvfast',SOURCES)
            else:
                wrapper=work/'variant.sv'
                wrapper.write_text(f'module variant; tb_kvfast #(.FAST({fast}),.OVERLAP({overlap})) tb(); endmodule\n')
                sim=build(work,args.windows_library,'variant',SOURCES+[wrapper])
            rows=[exercise(work,sim,*case,fast,overlap,args.vcd_dir) for case in cases]
            ablations.extend(dict(fast=fast,overlap=overlap,**row) for row in rows)
    # Compare every state word against the published original tile runs.
    original=Path(__file__).resolve().parents[2]/'results/kv_stationary/kvphy.csv'
    with original.open() as f:
        reference={(r['case'],int(r['causal']),int(r['decode'])):r for r in csv.DictReader(f)}
    for row in ablations:
        ref=reference[row['case'],row['causal'],row['decode']]
        for key in ['input_sha256','state_sha256']:
            assert row[key]==ref[key],(key,row)
        if not (row['fast'] or row['overlap']):
            assert row['cycles']==int(ref['cycles']) and row['launches']==ref['launches']
    if args.csv:
        write_csv(args.csv,rows)
    if args.ablations_csv:
        write_csv(args.ablations_csv,ablations)


if __name__=='__main__':
    main()
