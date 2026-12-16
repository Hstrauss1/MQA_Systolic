"""One-port drain and arithmetic simulation for the final permutation."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import hashlib
import numpy as np

from check_cached import PE, OUT, build, save, check_numeric, state, vectors, write_inputs


def exchange(j,c,k):
    if k and j<c//(2*k)*(2*k):
        return j-k if (j//k)%2 else j+k
    return j


def order(c,k):
    # Release and sort groups by logical address, then reverse inside a burst.
    # A smaller transfer unit is used only for k<4 sensitivity.
    unit = min(4,k) if k else 1
    if not k:
        return [(0,j) for j in range(c)]
    groups = []
    for j in range(0,c,unit):
        length = min(unit,c-j)
        x = exchange(j,c,k)
        groups.append((j-x,c-x-length,list(range(j,j+length))))
    return [(delay,j) for delay,_,rows in sorted(groups) for j in rows]


def schedule(c,k,roll):
    n = 2*c
    second = [n-1-exchange(j,c,k) for j in range(c)]
    if roll:
        loads = outputs = list(range(n))
        steps = 3*c
    else:
        loads = list(range(c))+second
        outputs = list(range(c))+[second[j] for _,j in order(c,k)]
        steps = n+2+k
    keys = [[-1]*c for _ in range(steps)]
    for j in range(c):
        for t in range(j+1):
            keys[t][j] = t
        q = c+j if roll else second[j]
        start = c if roll else j+2
        for t in range(q+1):
            keys[start+t][j] = t
    assert sum(t>=0 for row in keys for t in row)==n*(n+1)//2
    return loads,outputs,keys


def drain(c,k,ii):
    now = -k*ii
    for release,j in order(c,k):
        now = max(now,release*ii)+33
    return now


def simulate(w,c,k,lib,roll=False):
    h,f,n = 1,w,2*c
    mode = 'rolling' if roll else ('stagger' if k else 'pair')
    ii = 15+w+384//w
    b = 128//w
    loads,outputs,keys = schedule(c,k,roll)
    jobs = [(n,'random',0,0)]
    if w==4 and c==8 and k==4:
        jobs.append((n,'random',2,0))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        extra = work/'mode.sv'
        extra.write_text({'rolling':'\x60define STAGGER_ROLL\n','pair':'\x60define STAGGER_PAIR\n',
                          'stagger':'\n'}[mode])
        wrapper = work/'wrapper.sv'
        wrapper.write_text(f'module tb_case; tb_stagger #(.W({w}),.C({c}),.K({k})) test(); endmodule\n')
        cmd,env = build(work,lib,'tb_case',['sram_model.sv',*PE,'cached_pe.v','cached_store.v',
                       'cached_pair.v','cached_roll.v','stagger_drain.v','cached_stagger.v',
                       str(extra),'tb_stagger.sv',str(wrapper)])
        write_inputs(work/'cached.in',(w,h,c,n,f),jobs)
        with (work/'plan.in').open('w') as fd:
            for _ in jobs:
                print(len(keys),file=fd)
                for i,j in zip(loads,outputs):
                    print(i,j,file=fd)
                for t,row in enumerate(keys):
                    print(0,c,1,t,0,0,*row,file=fd)
        res = subprocess.run(cmd,cwd=work,env=env,text=True,capture_output=True)
        if res.returncode or 'PASS' not in res.stdout:
            raise RuntimeError((w,c,k,res.stdout,res.stderr))
        lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for job,(_,case,stalls,_) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(job)]
        received = {}
        for i in outputs:
            line = next(lines)
            assert line[:2]==['R',str(i)] and len(line)==36
            received[i] = state(line[2:],h,4)
        actual = np.stack([received[i] for i in range(n)])
        raw,norm = check_numeric(actual,*vectors(n,h,case),w)
        line = next(lines)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,late,active,load,finals,primes,early,masked = map(int,line[1:])
        assert active==n*(n+1)//2 and kv==n*b and steps==len(keys)
        assert masked==0 and primes==1 and load==(c+int(roll))*b
        ideal = kv+c*b+1+((3*c*ii+b+66) if roll else ((n+2)*ii+drain(c,k,ii)))
        if not stalls:
            assert cycles==ideal
        else:
            assert cycles>ideal and ow>2*k*ii
        rows.append(dict(mode=mode,lanes=w,heads=h,positions=c,tokens=n,swap=k,stalls=stalls,
             interval=ii,key_steps=steps,kv_cycles=kv,load_cycles=load,prime_cycles=primes,
             compute_cycles=steps*ii,exposed_output_beats=finals,second_tile_overlapped_beats=early,
             kv_wait=kw,q_wait=qw,out_wait=ow,exposed_q_out_wait=outside,turnover_extension=late,
             cycles=cycles,active_head_keys=active,raw_words=actual.size,max_abs_raw=raw,
             max_abs_normalized=norm,state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
        print('PASS',mode,w,c,k,stalls,cycles,flush=True)
    assert next(lines,None) is None
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--lanes',type=int,choices=[4,8])
    args = parser.parse_args()
    for w in ([args.lanes] if args.lanes else [4,8]):
        rows = []
        known = {}
        for c,k,roll in [(8,4,False),(8,0,False),(8,0,True),(4,1,False),(8,1,False)]:
            for row in simulate(w,c,k,args.windows_library,roll):
                assert known.setdefault(c,row['state_sha256'])==row['state_sha256']
                rows.append(row)
                OUT.mkdir(exist_ok=True,parents=True)
                save(OUT/f'stagger_w{w}.csv',rows)
