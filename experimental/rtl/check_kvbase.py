"""Test the scaled fused tiled comparator and collect optional port activity."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from check_cached import build, pack
from check_long_accuracy import fixed_exp, recurrence

SOURCES = ['sram_model.sv','fp32_math.v','fp32_exp_pipe.v','score_vpu.v',
           'kvbase.v','tb_kvbase.sv']


def vectors(case):
    rng = np.random.default_rng(5917+4)
    q = rng.normal(0,.35,(2,4,128)).astype('<f2')
    k,v = rng.normal(0,.35,(2,4,128)).astype('<f2')
    if case=='ties':
        k.fill(0)
        v[:,0] = [2**-24,-2**-24,2**-14,0.]
    elif case=='jump':
        q.fill(1)
        k.fill(0)
        k[:,0] = [-90.,-90.,50.,210.]
    elif case=='masked':
        k[-1] *= 32
        v[-1] *= 32
    elif case=='heads':
        q.fill(0)
        for h in range(2):
            q[h,:,h] = 1.
            k[:,h] = (np.arange(4)==h)
    return q,k,v


def inputs(work,q,k,v):
    # Low bits are head/column zero, then lane zero.
    qwords = q.reshape(2,4,4,32).transpose(1,3,0,2).reshape(128,8)
    kwords = k.reshape(2,2,4,32).transpose(0,3,1,2).reshape(64,8)
    vwords = v.reshape(2,2,32,4).transpose(0,2,1,3).reshape(64,8)
    for name,words in (('q',qwords),('k',kwords),('v',vwords)):
        (work/f'{name}.hex').write_text(''.join(pack(x)+'\n' for x in words))


def reference(q,k,v,mode):
    dots = {}
    outputs = {}
    max_error = 0.
    for i in range(3 if mode=='decode' else 0,4):
        n = 4 if mode=='dense' else i+1
        states = []
        for h in range(2):
            p = (q[h,i].astype('f4')*k[:n].astype('f4')).reshape(n,4,32)
            sums = np.zeros((n,4),dtype='f4')
            for j in range(32):
                sums += p[:,:,j]
            scores = (sums[:,0]+sums[:,1])+(sums[:,2]+sums[:,3])
            for j,s in enumerate(scores):
                dots[h,i,j] = pack(s)
            peaks = np.maximum.accumulate(scores)
            prev = np.r_[scores[:1],peaks[:-1]]
            factors = fixed_exp(np.minimum(prev,scores)-peaks)
            final = recurrence(v[:n],scores>prev,factors,np.float32)[-1]
            states.append(np.r_[peaks[-1],final])
            s64 = k[:n].astype('f8')@q[h,i].astype('f8')
            w = np.exp(s64-s64.max())
            expected = (w/w.sum())@v[:n].astype('f8')
            actual = final[1:].astype('f8')/float(final[0])
            np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=5e-6)
            max_error = max(max_error,float(np.max(np.abs(actual-expected))))
        a = np.asarray(states,dtype='<f4')
        for b in range(32):
            outputs[i,b] = [pack(a[:,0]),pack(a[:,1]),pack(a[:,2+4*b:6+4*b])]
    return dots,outputs,max_error


def run(work,simulation,mode,case,directory=None):
    data = vectors(case)
    inputs(work,*data)
    dots,outputs,error = reference(*data,mode)
    scores=len(dots)
    rows = np.zeros((2,4,130),dtype='<f4')
    cmd,env = simulation
    args = [f'+causal={int(mode!="dense")}',f'+decode={int(mode=="decode")}']
    if directory:
        args.append('+vcd')
    r = subprocess.run([*cmd,*args],cwd=work,env=env,capture_output=True,text=True,timeout=90)
    if r.returncode:
        raise RuntimeError(r.stdout[-2000:]+r.stderr[-2000:])
    keys,queries,times = [],[],[]
    cycles = None
    for line in (work/'events.txt').read_text().splitlines():
        op,when,*fields = line.split()
        if op=='D':
            key = tuple(map(int,fields[:3]))
            expected = dots.pop(key)
            assert fields[3]==expected,(op,key,fields[3],expected)
        elif op=='O':
            key = tuple(map(int,fields[:2]))
            expected = outputs.pop(key)
            assert fields[2:]==expected,(op,key,fields[2:],expected)
            times.append(int(when))
            i,b = key
            words = [np.frombuffer(bytes.fromhex(x)[::-1],'<f4') for x in fields[2:]]
            rows[:,i,0],rows[:,i,1] = words[:2]
            rows[:,i,2+4*b:6+4*b] = words[2].reshape(2,4)
        elif op=='Q':
            queries.append(int(fields[0]))
        elif op=='K':
            keys.append(int(fields[0]))
        elif op=='F':
            cycles = int(when)
        else:
            raise ValueError(line)
    assert not dots and not outputs and cycles is not None
    assert keys==list(range(64))
    assert sorted(queries)==list(range(96 if mode=='decode' else 0,128))
    assert len(set(times))==len(times) and max(times)<cycles
    print('PASS',mode,case,'cycles',cycles,'last output',max(times),
          'max normalized error',error,flush=True)
    if directory:
        directory.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(work/'ports.vcd',directory/'ports.vcd')
        (directory/'cycles.txt').write_text(str(cycles)+'\n')
    states = rows[:,3:4] if mode=='decode' else rows
    return dict(case=case,causal=int(mode!='dense'),decode=int(mode=='decode'),
                cycles=cycles,last_output=max(times),kv_pairs=len(keys)//16,
                head_queries=len(queries)//16,scores=scores,state_words=states.size,
                max_error=error,state_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
                input_sha256=hashlib.sha256(b''.join(a.tobytes() for a in data)).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path)
    parser.add_argument('--vcd-dir','--trace',type=Path)
    parser.add_argument('--csv',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        simulation = build(work,args.windows_library,'tb_kvbase',SOURCES)
        rows = [run(work,simulation,'causal','random',args.vcd_dir)]
        if args.vcd_dir is None:
            for mode in ('dense','decode'):
                rows.append(run(work,simulation,mode,'random'))
            for case in ('ties','jump','masked','heads'):
                rows.append(run(work,simulation,'causal',case))
                assert rows[-1]['cycles']==rows[0]['cycles']
    if args.csv:
        args.csv.parent.mkdir(parents=True,exist_ok=True)
        with args.csv.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
