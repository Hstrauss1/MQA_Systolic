"""Audit full, bidirectional four-tile waves against disjoint causal prefixes."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import PE, OUT as CACHE, build, check_numeric, pack, save, state, vectors, write_inputs

OUT = CACHE.parent/'cluster'


def activation(work,n,h,label):
    with np.load(OUT.parent/'activations/source'/(label+'.npz')) as tensors:
        q = tensors['q'][:h,2048-n:2048].transpose(1,0,2)
        k,v = tensors['k'][2048-n:2048],tensors['v'][2048-n:2048]
    with (work/'cached.in').open('w') as fd:
        print('1',file=fd)
        print(n,0,0,file=fd)
        for ki,vi in zip(k.reshape(-1,4),v.reshape(-1,4)):
            print(pack(ki),pack(vi),file=fd)
        for qi in q.reshape(n,h,32,4).transpose(0,2,1,3).reshape(-1,h,4):
            print(pack(qi),file=fd)
    return q,k,v


def oracle(c):
    # Build the entire per-column query chain without slot control logic.
    col = []
    retirement = []
    for j in range(c):
        tasks = []
        for q in (j,3*c-2-2*j,c+1+2*j,4*c-1-j):
            tasks += [(q,k) for k in range(q+1)]
            retirement.append((len(tasks),j,q))
        assert len(tasks)==8*c+2
        col.append(tasks)
    assert sorted(q for end,j,q in retirement)==list(range(4*c))
    links = []
    for t,occur in enumerate(zip(*col)):
        live = right = 0
        a = b = -1
        for j,(q,key) in enumerate(occur):
            if q<c:
                b = key
            elif c<=q<3*c and (q-c)%2==1:
                if j==c-1:
                    b = key
                else:
                    live |= 1<<j
                    assert col[j+1][t-1][1]==key
            elif j==0:
                a = key
            else:
                assert not live & (1<<(j-1))
                live |= 1<<(j-1)
                right |= 1<<(j-1)
                assert col[j-1][t-1][1]==key
        if min(a,b)>=0:
            assert (a>=2*c,a%2)!=(b>=2*c,b%2)
        links.append((t,live,right,a,b))
    return [row for end,j,row in sorted(retirement)],links


def run(work,cmd,env,c,h,mode,jobs,fixture=None,dump=False):
    n = 4*c
    order,schedule = oracle(c)
    args = [*cmd,f'+MODE={mode}']
    if dump:
        args.append('+DUMP')
    res = subprocess.run(args,cwd=work,env=env,capture_output=True,text=True)
    if res.returncode or 'PASS' not in res.stdout:
        raise RuntimeError((mode,res.stdout[-1300:],res.stderr))
    counts = iter(tuple(map(int,line.split()[1:])) for line in res.stdout.splitlines() if line.startswith('COUNT '))
    # A mixed-width conditional in the SystemVerilog display promotes
    # the idle -1 token sentinel to an unsigned 32-bit integer.
    checks = [tuple(-1 if int(x)==0xffffffff else int(x) for x in line.split()[1:])
              for line in res.stdout.splitlines() if line.startswith('SLOT ')]
    if checks:
        assert all(a==b for a,b in zip(checks,schedule,strict=True)),(checks,schedule)
    lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for i,(_,case,stall,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(i)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        received = {}
        for j in order:
            assert line[:2]==['R',str(j)] and len(line)==36
            received[j] = state(line[2:],h,4)
            line = next(lines)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,delay,active,hold = map(int,line[1:])
        assert kv==n*32 and steps==len(schedule) and active==h*n*(n+1)//2
        assert cycles==c*65+115*steps+outside+delay+hold
        if not stall and mode<3:
            assert cycles==c*65+115*steps+(0,32,n*32)[mode]
        if mode==3 and stall==2:
            assert hold>0 and delay>0
        peak,reads,writes,sources = next(counts)
        assert peak==c-1 and reads==writes==64*sum(live.bit_count() for _,live,*_ in schedule)
        assert sources==64*(11*c-1)
        actual = np.stack([received[j] for j in range(n)])
        q,k,v = fixture if fixture is not None else vectors(n,h,case)
        raw,norm = check_numeric(actual,q,k,v,4)
        sig = hashlib.sha256(actual.tobytes()).hexdigest()
        rows.append(dict(source=case,window_start=2048-n if fixture is not None else -1,
            tokens=n,head=0,heads=h,positions=c,protocol=('independent','shared16','serial','late')[mode],
            stalls=stall,compact_cycles=cycles,compact_error=norm,output_sha256=sig,raw_words=actual.size,
            active_head_keys=active,slots=steps,peak_live=peak,link_reads=reads,link_writes=writes,
            source_reads=sources,two_source_slots=mixed,external_wait=outside,slot_wait=delay,
            uv_hold=hold,macros=2*n+3*c*h+2*(c-1)))
        print('PASS',case,c,h,mode,cycles,norm,flush=True)
    assert next(lines,None) is None
    return rows


def test(lib,c,h,primary):
    n = c*4
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        path = work/'tb_case.sv'
        path.write_text(f'module tb_case; tb_asic #(.C({c}),.H({h})) top(); endmodule\n')
        cmd,env = build(work,lib,'tb_asic' if primary else 'tb_case',
                       ['sram_model.sv',*PE,'cached_pe.v','cached_pair.v','cluster_fused_pe.v',
                        'cached_compact.v','tb_compact.sv',str(path)])
        if primary:
            for mode in (0,1,2):
                for label in ('baseline','reuse'):
                    tensors = activation(work,n,h,label)
                    result = run(work,cmd,env,c,h,mode,[(n,label,0,0)],tensors,mode==0)
                    rows.extend(result)
                    if mode==0:
                        (OUT/f'compact_{label}.vcd').write_bytes((work/'compact.vcd').read_bytes())
                        save(OUT/'compact.csv',rows)
                if mode==0:
                    _,schedule = oracle(c)
                    save(OUT/'compact_slots.csv',[dict(slot=t,live_mask=live,right_mask=right,
                        left_source=a,other_source=b) for t,live,right,a,b in schedule])
        jobs = [(n,'random',1,i) for i in (1,2,3)]
        jobs += [(n,'random',2,0),(n,'late',0,0),(n,'tie',1,0)] if primary else [(n,'random',2,0)]
        write_inputs(work/'cached.in',(4,h,c,n,4),jobs)
        rows.extend(run(work,cmd,env,c,h,3,jobs))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows = test(args.windows_library,4,1,True)
    rows.extend(test(args.windows_library,3,2,False))
    save(OUT/'compact_checks.csv',rows)
