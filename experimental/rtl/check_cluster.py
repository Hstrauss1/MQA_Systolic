"""Compare rotating token banks against paired SRAM links on identical traces."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import PE, OUT as CACHE, build, check_numeric, save, state, vectors, write_inputs

OUT = CACHE.parent/'cluster'
# W H C K F
CONFIGS = {'small':(4,1,4,2,4), 'wide':(4,1,8,4,4),
           'tail':(8,2,5,3,8), 'single':(4,1,4,4,4)}


def test(name,lib):
    w,h,c,k,f = CONFIGS[name]
    n = 2*c
    jobs = [(n,'random',0,0)]
    if name=='small':
        jobs = [(n,'random',1,i) for i in (1,2,3)]
        jobs += [(n,'random',stall,0) for stall in (0,1,2)] + [(n,'late',0,0),(n,'tie',2,0)]
    elif name in ('wide','tail'):
        jobs.append((n,'random',2,0))
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        wrapper = work/'wrapper.sv'
        wrapper.write_text(f'module tb_case; tb_cluster #(.W({w}),.H({h}),.C({c}),'
                           f'.N({n}),.F({f}),.K({k})) test(); endmodule\n')
        cmd,env = build(work,lib,'tb_case',['sram_model.sv',*PE,'cached_pe.v','cached_store.v',
                     'cached_pair.v','cached_cluster.v','tb_cached_pair.sv','tb_cluster.sv',str(wrapper)])
        write_inputs(work/'cached.in',(w,h,c,n,f),jobs)
        res = subprocess.run(cmd,cwd=work,env=env,text=True,capture_output=True)
        if res.returncode or 'PASS' not in res.stdout:
            raise RuntimeError((name,res.stdout,res.stderr))
        counts = iter(line.split()[1:] for line in res.stdout.splitlines() if line.startswith('COUNTS '))
        lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for i,(length,case,stall,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(i)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        received = {}
        for j in [*range(c),*reversed(range(c,n))]:
            assert line[:2]==['R',str(j)] and len(line)==36
            received[j] = state(line[2:],h,4)
            line = next(lines)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,late,active = map(int,line[1:])
        ii = 15+w+384//w
        assert kv==length*(128//f) and steps==length+2 and active==h*length*(length+1)//2
        assert cycles==kv+c*(128//w+33)+1+steps*ii+kw+outside+late
        assert stall or cycles==kv+c*(128//w+33)+1+steps*ii
        actual = np.stack([received[j] for j in range(n)])
        raw,norm = check_numeric(actual,*vectors(n,h,case),w)
        cr,cw,rr,rw,pr,pw,sr,sw = map(int,next(counts))
        assert cr==rr==sum(n-j for j in range(1,c))*64
        assert cw==sum(n-a for a in [1,*range(k,c,k)])*64
        assert rw==sum(n-j for j in range(c-1))*64
        assert sr==3*c*64 and sw==n*64
        rows.append(dict(design=name,lanes=w,heads=h,positions=c,cluster_size=k,tokens=n,
            pairs_per_beat=f,case=case,stalls=stall,cycles=cycles,interval=ii,active_head_keys=active,
            cluster_reads=cr,cluster_writes=cw,paired_link_reads=rr,paired_link_writes=rw,
            pe_reads=pr,pe_writes=pw,cache_reads=sr,cache_writes=sw,raw_words=actual.size,
            max_abs_raw=raw,max_abs_normalized=norm,state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
    assert next(lines,None) is None and next(counts,None) is None
    assert len({r['state_sha256'] for r in rows if r['case']=='random'})==1
    print('PASS',name,'cycles',rows[0]['cycles'],'writes',rows[0]['cluster_writes'],
          'max abs normalized',max(r['max_abs_normalized'] for r in rows),flush=True)
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--design',nargs='+',choices=CONFIGS)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows = []
    for name in args.design or CONFIGS:
        records = test(name,args.windows_library)
        save(OUT/f'rtl_{name}.csv',records)
        rows.extend(records)
    if not args.design:
        save(OUT/'rtl.csv',rows)
