"""Run the unchanged W4 tiled cached array on the score wave's causal inputs.

Use the last N positions and first H heads of each activation file. The tail
is an isolated prompt, so local row zero attends only to local key zero.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import tempfile

from check_cached import HERE, PE, build, check_numeric, pack, save, software, state, vectors
import numpy as np


OUT = HERE.parents[1]/'results/stationary'
SOURCES = ('baseline', 'reuse', 'random', 'late', 'tie')
C = 2
W = F = 4
D = 128


def inputs(n, h, source):
    if source in ('baseline', 'reuse'):
        with np.load(OUT.parent/'activations/source'/(source+'.npz')) as src:
            q = src['q'][:h,-n:].transpose(1,0,2)
            k, v = (src[a][-n:] for a in ('k','v'))
        assert q.shape == (n,h,D) and k.shape == v.shape == (n,D)
        assert q.dtype == k.dtype == v.dtype == np.dtype('<f2')
        return q,k,v
    return vectors(n,h,source)


def serial_comparison(actual,q,k,v):
    """Serial reduction supports comparison to the wave's W1 dot-product order."""
    n,h,_ = actual.shape
    serial = np.empty_like(actual)
    for i in range(n):
        for j in range(h):
            serial[i,j] = software(q[i,j],k[:i+1],v[:i+1],1)[0][-1,1:]
    reference = serial[:,:,2:].astype('f8') / serial[:,:,1:2]
    observed = actual[:,:,2:].astype('f8') / actual[:,:,1:2]
    np.testing.assert_allclose(observed,reference,rtol=1e-5,atol=5e-6)
    return dict(serial_software_sha256=hashlib.sha256(serial.tobytes(order='C')).hexdigest(),
                max_abs_vs_serial=float(np.max(np.abs(reference-observed))))


def check(n,h,lib,long=False):
    jobs = [('baseline',0)] if long else [(s,b) for s in SOURCES for b in (0,1)]
    data = {s:inputs(n,h,s) for s in SOURCES}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        wrapper = work/'wrapper.sv'
        wrapper.write_text(f'module tb_control; tb_cached_array #(.W({W}),.H({h}),'
                           f'.C({C}),.N({n}),.F({F})) test(); endmodule\n')
        command,env = build(work,lib,'tb_control',['sram_model.sv',*PE,'cached_pe.v',
                           'cached_store.v','cached_array.v','tb_cached_array.sv',str(wrapper)])
        with (work/'cached.in').open('w') as fd:
            print(len(jobs),file=fd)
            for source,stalls in jobs:
                print(n,stalls,0,file=fd)
                q,k,v = data[source]
                for ki,vi in zip(k.reshape(-1,F),v.reshape(-1,F)):
                    print(pack(ki),pack(vi),file=fd)
                for qi in q.reshape(n,h,-1,W).transpose(0,2,1,3).reshape(-1,h,W):
                    print(pack(qi),file=fd)
        sim = subprocess.run(command,cwd=work,env=env,text=True,capture_output=True,timeout=900)
        if sim.returncode or f'PASS {len(jobs)} commands' not in sim.stdout:
            raise RuntimeError((n,h,sim.stdout,sim.stderr))
        lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for job,(source,stalls) in enumerate(jobs):
        assert next(lines) == ['BEGIN',str(job)]
        actual = np.empty((n,h,D+2),dtype='<f4')
        for i in range(n):
            payload = next(lines)
            assert payload[:2] == ['R',str(i)] and len(payload) == 36
            actual[i] = state(payload[2:],h,W)
        counts = next(lines)
        assert counts[0] == 'T'
        cycles,kv,qc,steps,tiles,out,kw,qw,ow,active = map(int,counts[1:])
        assert (kv,qc,out) == (n*D//F,n*D//W,n*33)
        assert active == h*n*(n+1)//2
        assert steps == sum(range(n,0,-C)) and tiles == (n+C-1)//C
        compute = steps*115
        assert cycles == kv+qc+out+tiles+compute+kw+qw+ow
        assert min(kw,qw,ow) >= 0
        assert (ow >= 2*n if stalls else kw+qw+ow == 0)
        raw,err = check_numeric(actual,*data[source],W)
        sha = hashlib.sha256(actual.tobytes(order='C')).hexdigest()
        if stalls:
            np.testing.assert_array_equal(actual.view('<u4'),unblocked.view('<u4'))
        else:
            unblocked = actual
        rows.append(dict(source=source,tokens=n,heads=h,cycles=cycles,stalls=stalls,
                         output_sha256=sha,columns=C,lanes=W,pairs_per_beat=F,
                         kv_cycles=kv,q_cycles=qc,output_cycles=out,prime_cycles=tiles,
                         key_steps=steps,compute_cycles=compute,active_head_keys=active,
                         kv_wait=kw,q_wait=qw,out_wait=ow,max_abs_raw=raw,
                         max_abs_error=err,software_fp32_words=actual.size,
                         **serial_comparison(actual,*data[source])))
    assert next(lines,None) is None
    print(f'PASS N={n} H={h} {len(rows)} jobs, {rows[0]["cycles"]} unstalled, '
          f'max normalized error {max(r["max_abs_error"] for r in rows):.3g}',flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--long',action='store_true')
    args = parser.parse_args()
    lib = args.windows_library
    OUT.mkdir(parents=True,exist_ok=True)
    if args.long:
        save(OUT/'wave_control_long.csv',check(32,2,lib,True))
        raise SystemExit(0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(check,n,h,lib) for n in (8,16) for h in (1,2)]
        rows = [row for run in runs for row in run.result()]
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'wave_control.csv',rows)
