"""Check on-chip feedback against a fresh run of the software-carry SRAM bench."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from check_cached import PE, build, pack, save, state, vectors
from check_long_accuracy import software
from check_icarus import HERE

ROOT = HERE.parents[1]
OUT = ROOT/'results/stationary'
sys.path.insert(0,str(ROOT/'experimental/asic'))
import banked


def compile_pair(work,lib):
    # Redirect the normal generator into the temporary directory.
    original = banked.ROOT
    try:
        banked.ROOT = work
        src = work/'experimental/rtl/linked_array.v'
        src.parent.mkdir(parents=True)
        src.write_bytes((HERE/src.name).read_bytes())
        array = banked.generate()
    finally:
        banked.ROOT = original
    rtl = ['sram_model.sv',*PE,'linked_pe.v','payload_sram.v','stationary_kv_sram.v',str(array)]
    hw = build(work,lib,'tb_carry_loop',[*rtl,'carry_loop.v','tb_carry_loop.sv'])
    bench = (HERE/'tb_linked_array.sv').read_text()
    old = 'linked_array #(.W(W),.H(H),.C(C),'
    assert bench.count(old)==1
    bench = bench.replace(old,'banked_array #(.W(W),.H(H),.C(C),.SRAM(1),')
    tb = work/'ref.sv'
    tb.write_text(bench+'\nmodule tb_ref; tb_linked_array #(.W(4),.H(1),.C(2)) t(); endmodule\n')
    sw = build(work,lib,'tb_ref',[*rtl,str(tb)])
    return hw,sw


def run(work,sim,filename):
    cmd,env = sim
    p = subprocess.run(cmd,cwd=work,env=env,text=True,capture_output=True,timeout=150)
    if p.returncode or 'PASS' not in p.stdout:
        raise RuntimeError((p.stdout[-1600:],p.stderr[-800:]))
    return [s.split() for s in (work/filename).read_text().splitlines()]


def digest(a):
    return hashlib.sha256(a.astype('<f4').tobytes()).hexdigest()


def compare(work,hw,sw,label,n,stall,known):
    real = label in ('baseline','reuse')
    if real:
        with np.load(OUT.parent/'activations/source'/(label+'.npz')) as f:
            q = f['q'][0,2048-n:2048]
            k,v = (f[name][2048-n:2048] for name in ('k','v'))
    else:
        q,k,v = vectors(n,1,label)
        q = q[:,0]
    def write(block):
        with (work/'linked.in').open('w') as f:
            print(n,block,file=f)
            for a,b,c in zip(k.reshape(-1,4),v.reshape(-1,4),q.reshape(-1,4)):
                print(pack(a),pack(b),pack(c),file=f)
    write(stall)
    lines = run(work,hw,'loop.out')
    write(0)
    ref = run(work,sw,'linked.out')
    assert [r for r in lines if r[0]=='R']==[r for r in ref if r[0]=='R']
    times = [r for r in lines if r[0]=='T']
    refs = [r for r in ref if r[0]=='T']
    if not stall:
        assert times==refs
    outputs,restored,finished = {},{},{}
    for r in lines:
        if r[0] in ('R','I'):
            key = tuple(map(int,r[1:3]))
            table = outputs if r[0]=='R' else restored
            assert key not in table
            table[key] = state(r[3:],1,4)[0]
        if r[0]=='F':
            assert int(r[1]) not in finished
            finished[int(r[1])] = state(r[2:],1,4)[0]
    cycles,slots,count,qr,qw,ur,uw,mr,mw,peak_r,peak_w,kw,qwait,owait = map(int,lines[-1][1:])
    assert lines[-1][0]=='C'
    expected = [(b,i) for b in range(0,n,2) for i in range(b,n)]
    assert list(outputs)==expected and list(restored)==[(b,i) for b,i in expected if b>0]
    assert list(finished)==list(range(n))
    saved = len(expected)-n
    assert count==len(expected) and slots==count+len(times)
    assert (qr,qw,ur,uw,mr,mw)==(32*saved,32*max(n-2,0),64*saved,64*saved,saved,saved)
    ideal = 32*n+115*slots
    assert ideal==sum(int(t[2])+int(t[3]) for t in refs)
    assert cycles==sum(int(t[2])+int(t[3]) for t in times)
    assert cycles==ideal+kw+qwait+owait,(cycles,ideal,kw,qwait,owait)
    states,errors = [],[]
    for (b,i),actual in outputs.items():
        end = min(i+1,b+2)
        exact = software(q[i],k[:end],v[:end],4)[0][-1,1:]
        np.testing.assert_array_equal(actual.view('u4'),exact.view('u4'))
        scores = k[:end].astype('f8')@q[i].astype('f8')/np.sqrt(128)
        m = scores.max()
        weights = np.exp(scores-m)
        gold = np.r_[m,weights.sum(),weights@v[:end].astype('f8')]
        np.testing.assert_allclose(actual,gold,rtol=2e-5,atol=3e-5)
        norm,truth = actual[2:].astype('f8')/actual[1],gold[2:]/gold[1]
        np.testing.assert_allclose(norm,truth,rtol=1e-5,atol=5e-6)
        errors.append(float(np.max(np.abs(norm-truth))))
        if b:
            assert digest(restored[b,i])==digest(outputs[b-2,i])
        if end==i+1:
            assert digest(actual)==digest(finished[i])
        if real and known:
            assert digest(actual)==known[label,b,i]
        states.append(dict(source=label,tokens=n,stalls=stall,pass_id=b//2+1,query=i,
            action='finish' if end==i+1 else 'save',normalized_error=errors[-1],
            reinjected_sha256=digest(restored[b,i]) if b else '',state_sha256=digest(actual)))
    passes = [dict(source=label,tokens=n,stalls=stall,pass_id=b//2+1,base=b,
                   loaded_kv=min(n-b,2),injected=n-b,restored=n-b if b else 0,
                   saved=max(n-b-2,0),load_cycles=load,compute_cycles=comp,cycles=load+comp)
              for b,load,comp in (map(int,r[1:]) for r in times)]
    summary = dict(source=label,tokens=n,stalls=stall,reset_mid_write=int(stall and n==8),
        passes=len(times),slots=slots,states=count,restored=saved,active_keys=n*(n+1)//2,
        cycles=cycles,software_no_stall_cycles=ideal,kv_stall=kw,q_stall=qwait,output_stall=owait,
        q_read_bytes=8*qr,q_write_bytes=8*qw,u_read_bytes=8*ur,u_write_bytes=8*uw,
        ml_read_bytes=8*mr,ml_write_bytes=8*mw,peak_read_bytes=8*peak_r,peak_write_bytes=8*peak_w,
        carry_macros=19,total_macros=26,carry_capacity_bytes=4864,peak_live_bytes=776*max(n-2,0),
        max_abs_normalized=max(errors),output_sha256=digest(np.stack(list(finished.values()))))
    print('PASS',label,n,stall,cycles,max(errors),flush=True)
    return summary,states,passes


def main(lib):
    OUT.mkdir(parents=True,exist_ok=True)
    known = {}
    if (OUT/'prefixes.csv').exists():
        with (OUT/'prefixes.csv').open() as f:
            known = {(d['source'],int(d['first_kv']),int(d['query'])):d['state_sha256'] for d in csv.DictReader(f)}
    rows,states,passes = [],[],[]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hw,sw = compile_pair(work,lib)
        for label,n in [('baseline',8),('reuse',8),('random',8),('tie',1),('random',2),
                        ('tie',3),('random',4),('late',5),('tie',6),('random',7)]:
            for stall in (0,1):
                row,trace,times = compare(work,hw,sw,label,n,stall,known)
                if stall:
                    assert row['output_sha256']==rows[-1]['output_sha256']
                rows.append(row); states.extend(trace); passes.extend(times)
    save(OUT/'loop_checks.csv',rows)
    save(OUT/'loop_states.csv',states)
    save(OUT/'loop_passes.csv',passes)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    main(parser.parse_args().windows_library)
