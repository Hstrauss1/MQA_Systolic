"""Check both planes of the two-head by two-column wave, including pass feedback."""
import argparse
import csv
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from check_cached import pack,unpack,state,build,software,vectors
from check_carry_loop import OUT,run


def exercise(work,sim,label,stalls,early,stream):
    if label in ('baseline','reuse'):
        with np.load(OUT.parent/'activations/source'/(label+'.npz')) as raw:
            q = raw['q'][:2,-8:].transpose(1,0,2)
            k,v = [raw[a][-8:] for a in ('k','v')]
    else:
        q,k,v = vectors(8,2,label)
    with (work/'wave.in').open('w') as f:
        print(stalls,file=f)
        for b in range(0,8,2):
            for j in range(128):
                print(pack(k[b:b+2,j]),pack(v[b:b+2,j]),file=f)
        for i in range(8):
            for j in range(128):
                print(pack(q[i,:,j]),file=f)
    lines = run(work,sim,'wave.out')
    ref = {(h,i):software(q[i,h],k,v,1)[0] for h in range(2) for i in range(8)}
    starts, scores, completed, trace, upper = {}, {}, {}, [], {}
    u,ml = [], []
    for row in lines:
        if row[0]=='Q':
            t,i,b = map(int,row[1:])
            assert (i,b) not in starts
            starts[i,b] = t
        elif row[0]=='A':
            t,h,i,j = map(int,row[1:5])
            assert (h,i,j) not in upper
            upper[h,i,j]=t
        elif row[0] in ('S','R'):
            t,h,i,j = map(int,row[1:5])
            key = h,i,j
            gold = ref[h,i][j]
            if row[0]=='S':
                assert key not in scores
                scores[key] = t
                if j%2==0:
                    upper[key]=t
                np.testing.assert_array_equal(unpack(row[5]).view('u4'),gold[:1].view('u4'))
                if not stalls:
                    assert t==starts[i,j-j%2]+130+h+j%2
            else:
                assert key in scores and key not in completed and j<=i
                got = state(row[5:],1,4)[0]
                np.testing.assert_array_equal(got.view('u4'),gold[1:].view('u4'))
                completed[key] = t
                assert t==upper[key]+77==scores[h,i,j-j%2]+77+(11 if early else 77)*(j%2)
                trace.append(dict(source=label,early=early,stream=stream,stalls=stalls,head=h,query=i,key=j,
                                  issue=starts[i,j-j%2],score_clock=scores[key],vpu_start=upper[key],vpu_done=t,
                                  score=float(gold[0]),maximum=float(got[0]),
                                  denominator=float(got[1]),u0=float(got[2])))
        elif row[0]=='O':
            assert int(row[1])==len(u)
            ml.append(np.stack([unpack(x) for x in row[2:4]],axis=1))
            u.append(unpack(row[4]).reshape(2,4))
    assert set(starts)=={(i,b) for b in range(0,8,2) for i in range(b,8)}
    assert set(scores)=={(h,i,b+j) for i,b in starts for h in range(2) for j in range(2)}
    assert set(completed)=={(h,i,j) for h in range(2) for i in range(8) for j in range(i+1)}
    for (i,b),t in starts.items():
        if b:
            assert max(completed[h,i,b-1] for h in range(2))<t
            if i==b and stream and not stalls:
                assert t==upper[1,7,b-1]+12 < completed[1,7,b-1]
    words = np.array(u).reshape(8,32,2,4).transpose(0,2,1,3).reshape(8,2,128)
    tags = np.array(ml).reshape(8,32,2,2)
    assert np.all(tags==tags[:,0:1])
    states = np.concatenate([tags[:,0],words],axis=2)
    err = 0.
    for i in range(8):
        logits = q[i].astype('f8') @ k[:i+1].astype('f8').T / np.sqrt(128)
        weights = np.exp(logits-logits.max(axis=1,keepdims=True))
        out = (weights@v[:i+1].astype('f8'))/weights.sum(axis=1,keepdims=True)
        norm = states[i,:,2:].astype('f8')/states[i,:,1:2]
        np.testing.assert_allclose(norm,out,rtol=1e-5,atol=5e-6)
        err=max(err,float(np.max(np.abs(norm-out))))
        for h in range(2):
            np.testing.assert_array_equal(states[i,h].view('u4'),ref[h,i][i,1:].view('u4'))
    assert lines[-1][0]=='T'
    reads,writes=map(int,lines[-1][2:])
    assert reads==32*len(completed)//2 and writes==32*8
    r=dict(source=label,early=early,stream=stream,stalls=stalls,tokens=8,heads=2,columns=2,passes=4,
           v_reads=reads,v_writes=writes,
           issued_queries=len(starts),scores=len(scores),vpu_updates=len(completed),
           cycles=int(lines[-1][1]),max_abs_error=err,output_sha256=hashlib.sha256(states.tobytes()).hexdigest())
    print(r,flush=True)
    return r,trace


def main(lib):
    rows,events=[],[]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        labels=['random','tie','late']
        if (OUT.parent/'activations/source/baseline.npz').is_file():
            labels=['baseline','reuse']+labels
        else:
            print('Synthetic inputs only. No activation fixtures installed.')
        gold={}
        for early,stream in ((1,1),(1,0),(0,0),(0,1)):
            top=work/'top.sv'
            top.write_text(f'module top; tb_score_wave #(.EARLY({early}),.STREAM({stream})) bench(); endmodule\n')
            sim=build(work,lib,'top',['sram_model.sv','fp32_math.v','fp32_exp_pipe.v',
                      'systolic_scores.v','score_vpu.v','score_wave.v','tb_score_wave.sv',str(top)])
            for label in labels:
                for stalls in (0,1):
                    r,e=exercise(work,sim,label,stalls,early,stream)
                    assert gold.setdefault(label,r['output_sha256'])==r['output_sha256']
                    rows.append(r)
                    if label=='baseline' and not stalls:
                        events.extend(e)
    OUT.mkdir(exist_ok=True,parents=True)
    for name,data in [('score_wave',rows),('score_events',events)]:
        if data:
            file=OUT/(name+('_synthetic' if not events else '')+'.csv')
            with file.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
                w.writeheader()
                w.writerows(data)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--windows-library',type=Path)
    main(cli.parse_args().windows_library)
