"""Simulate the query-resident array and audit state, handshakes and cycle totals."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

from check_icarus import HERE, run, standalone
from check_long_accuracy import software
from check_linked import exercise, pack, unpack
import numpy as np

OUT = HERE.parents[1]/'results/cached'
# W lanes, H heads, C positions, N cache capacity, F fill width
CONFIGS = dict(a4=(4,1,2,8,4), a8=(8,1,2,8,8),
               b4=(4,1,4,8,4), b8=(8,1,4,8,8),
               p4=(4,2,3,6,4), p8=(8,2,3,6,8),
               m4=(4,2,3,11,64), m8=(8,2,3,11,64),
               x4=(4,2,1,9,16), x8=(8,2,3,13,16),
               tiny=(4,1,1,1,64), h32=(4,32,1,2,64))
PE = ['fp32_math.v','fp32_exp.v','fp32_exp_pipe.v','attention_pe.v']


def build(work, lib, top, sources):
    target = work/(top+'.vvp')
    if lib:
        vvp, env = standalone(lib.resolve(), work, target, top, sources)
    else:
        run('iverilog','-g2012','-s',top,'-o',target,*sources)
        vvp, env = 'vvp', None
    return [vvp, target], env


def vectors(n, h, case):
    rng = np.random.default_rng(212+n)
    q = rng.normal(size=(n,h,128)).astype('<f2')
    k, v = rng.normal(size=(2,n,128)).astype('<f2')
    if case == 'tie':
        k.fill(0)
    elif case == 'late':
        q[:,0].fill(1)
        k[-1].fill(8)
    return q,k,v


def make_jobs(c, n, h):
    if n == 1 or h > 4:
        full = [(n,'random')]
    else:
        full = [(1,'single'), (c,'random'), (c+1,'tie'), (2*c,'late'), (n,'random')]
    jobs = [(min(2,n),'random',1,abort) for abort in (1,2,3)]
    return jobs + [(size,case,stall,0) for size,case in full for stall in (0,1)]


def write_inputs(file, cfg, jobs):
    w,h,c,n,f = cfg
    with file.open('w') as fd:
        print(len(jobs),file=fd)
        for length,case,stalls,abort in jobs:
            print(length,stalls,abort,file=fd)
            q,k,v = vectors(length,h,case)
            for ki,vi in zip(k.reshape(-1,f),v.reshape(-1,f)):
                print(pack(ki),pack(vi),file=fd)
            for qi in q.reshape(length,h,-1,w).transpose(0,2,1,3).reshape(-1,h,w):
                print(pack(qi),file=fd)


def state(fields, h, w):
    m,l = map(unpack,fields[:2])
    u = np.stack([unpack(a).reshape(h,w) for a in fields[2:]],axis=1).reshape(h,128)
    return np.column_stack((m,l,u))


def check_numeric(actual, q, k, v, w):
    raw_error = normalized_error = 0.
    for i,received in enumerate(actual):
        end = i+1
        for head,words in enumerate(received):
            exact = software(q[i,head],k[:end],v[:end],w)[0][-1,1:]
            np.testing.assert_array_equal(words.view('u4'),exact.view('u4'),
                                          err_msg=f'FP32 mismatch row {i} head {head}')
        logits = q[i].astype('f8') @ k[:end].astype('f8').T / np.sqrt(128)
        top = logits.max(axis=1)
        weights = np.exp(logits-top[:,None])
        reference = np.column_stack((top,weights.sum(axis=1),weights@v[:end].astype('f8')))
        np.testing.assert_allclose(received,reference,rtol=2e-5,atol=3e-5)
        raw_error = max(raw_error,float(np.max(np.abs(received-reference))))
        norm = received[:,2:].astype('f8') / received[:,1:2]
        expected = reference[:,2:] / reference[:,1:2]
        np.testing.assert_allclose(norm,expected,rtol=1e-5,atol=5e-6)
        normalized_error = max(normalized_error,float(np.max(np.abs(norm-expected))))
    return raw_error,normalized_error


def audit(work, name, jobs):
    w,h,c,n,f = CONFIGS[name]
    lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows, unblocked = [], {}
    for job,(length,case,stalls,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(job)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        states = []
        for i in range(length):
            assert line[:2]==['R',str(i)] and len(line)==36
            states.append(state(line[2:],h,4))
            line = next(lines)
        assert line[0]=='T'
        cycles,kv,q,steps,tiles,out,kw,qw,ow,active = map(int,line[1:])
        assert kv==length*(128//f) and q==length*(128//w) and out==length*33
        assert active==h*length*(length+1)//2
        assert steps==sum(range(length,0,-c)) and tiles==(length+c-1)//c
        ii = 15+w+384//w
        assert cycles==kv+q+out+tiles+steps*ii+kw+qw+ow
        assert (stalls and ow>=2*length) or (not stalls and kw+qw+ow==0)
        actual = np.stack(states)
        raw, norm = check_numeric(actual,*vectors(length,h,case),w)
        if stalls:
            np.testing.assert_array_equal(actual.view('u4'),unblocked[length,case].view('u4'))
        else:
            unblocked[length,case] = actual
        rows.append(dict(
            design=name, lanes=w, heads=h, positions=c, max_n=n, pairs_per_beat=f,
            cache_macros=(f//2)*((n*(128//f)+31)//32), local_macros=h*c*(3 if w==4 else 4),
            tokens=length, case=case, stalls=stalls, tiles=tiles, key_steps=steps, interval=ii,
            kv_cycles=kv, q_cycles=q, prime_cycles=tiles, compute_cycles=steps*ii,
            output_cycles=out, kv_wait=kw, q_wait=qw, out_wait=ow, cycles=cycles,
            active_head_keys=active, max_abs_raw=raw, max_abs_normalized=norm,
            state_words=actual.size, state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
    assert next(lines,None) is None
    return rows,unblocked


def test(name, lib):
    w,h,c,n,f = cfg = CONFIGS[name]
    jobs = make_jobs(c,n,h)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        wrapper = work/'wrapper.sv'
        wrapper.write_text(f'module tb_case; tb_cached_array #(.W({w}),.H({h}),.C({c}),'
                           f'.N({n}),.F({f})) test(); endmodule\n')
        command,env = build(work,lib,'tb_case',['sram_model.sv',*PE,'cached_pe.v',
                             'cached_store.v','cached_array.v','tb_cached_array.sv',str(wrapper)])
        write_inputs(work/'cached.in',cfg,jobs)
        res = subprocess.run(command,cwd=work,env=env,text=True,capture_output=True,timeout=600)
        if res.returncode or 'PASS' not in res.stdout:
            raise RuntimeError((name,res.stdout,res.stderr))
        rows,unblocked = audit(work,name,jobs)
        linked = []
        if name in ('m4','m8'):
            mode = f'l{w}'
            command, env = build(work,lib,'tb_'+mode,[*PE,'linked_pe.v','linked_array.v',
                                                       'tb_linked_array.sv'])
            for (size,case),expected in unblocked.items():
                payload,stats = exercise(work,command,env,mode,size,0,case)
                final = {int(line[2]):state(line[3:],h,w) for line in payload}
                actual = np.stack([final[i] for i in range(size)])
                np.testing.assert_array_equal(expected.view('u4'),actual.view('u4'))
                linked.append(dict(cached=name,linked=mode,tokens=size,case=case,
                              state_words=actual.size,
                              state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
        print(f'PASS {name}: {len(rows)} prompts + 3 aborts, {len(linked)} linked RTL checks, '
              f'max normalized error {max(r["max_abs_normalized"] for r in rows):.3g}',flush=True)
        return rows,linked


def save(path, rows):
    with path.open('w',newline='') as fd:
        writer = csv.DictWriter(fd,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--design',nargs='+',choices=CONFIGS,help='Subset only, skip writing aggregate CSVs')
    args = parser.parse_args()
    completed,checked = [],[]
    for name in args.design or CONFIGS:
        rows,linked = test(name,args.windows_library)
        completed.extend(rows)
        checked.extend(linked)
    if not args.design:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'runs.csv',completed)
        save(OUT/'linked_states.csv',checked)
