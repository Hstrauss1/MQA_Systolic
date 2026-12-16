"""Verify paired bidirectional bank rotation against the original runs."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import PE, build, check_numeric, save, state, vectors, write_inputs
from check_compact import OUT, activation, oracle


def expected_words(c):
    # Reconstruct token sources independently from directed edges.
    # Only entries through either end of a pair need a write.
    order, schedule = oracle(c)
    full = retained = 0
    for t,live,right,a,b in schedule:
        full += live.bit_count()
        for j in range(0,c-2,2):
            if (right>>(j+1)) & 1:
                assert (schedule[t-1][2]>>j) & 1
                retained += 1
            if ((live & ~right)>>j) & 1:
                assert ((schedule[t-1][1] & ~schedule[t-1][2])>>(j+1)) & 1
                retained += 1
    pairs = (c-1)//2
    assert full==(c-1)*(15*c-2)//2
    assert retained==pairs*(8*c-4-pairs)
    return 64*full,64*(full-retained)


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
    checks = [tuple(-1 if int(x)==0xffffffff else int(x) for x in line.split()[1:])
              for line in res.stdout.splitlines() if line.startswith('SLOT ')]
    if checks:
        assert checks==schedule
    lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    with (OUT/'compact_checks.csv').open() as fd:
        known = {(d['source'],int(d['positions']),d['protocol']):d for d in csv.DictReader(fd)}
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
        peak,reads,writes,sources = next(counts)
        assert peak==c-1 and (reads,writes)==expected_words(c)
        assert sources==64*(11*c-1)
        actual = np.stack([received[j] for j in range(n)])
        q,k,v = fixture if fixture is not None else vectors(n,h,case)
        raw,norm = check_numeric(actual,q,k,v,4)
        sig = hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest()
        protocol = ('independent','shared16','serial','late')[mode]
        original = known[case,c,protocol]
        assert sig==original['output_sha256']
        assert cycles==int(original['compact_cycles'])
        assert reads==int(original['link_reads'])
        previous = int(original['link_writes'])
        rows.append(dict(source=case,window_start=2048-n if fixture is not None else -1,
            tokens=n,head=0,heads=h,positions=c,protocol=protocol,
            stalls=stall,compact_swap_cycles=cycles,compact_swap_error=norm,output_sha256=sig,raw_words=actual.size,
            active_head_keys=active,slots=steps,peak_live=peak,link_reads=reads,link_writes=writes,
            original_writes=previous,write_reduction=1-writes/previous,
            source_reads=sources,two_source_slots=mixed,external_wait=outside,slot_wait=delay,
            uv_hold=hold,macros=2*n+3*c*h+2*(c-1)))
        print('PASS',case,c,h,mode,cycles,norm,reads,writes,flush=True)
    assert next(lines,None) is None
    return rows


def test(lib,c,h,primary):
    n = 4*c
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        path = work/'tb_case.sv'
        tb = Path(__file__).with_name('tb_compact.sv').read_text()
        assert tb.count('cached_compact #')==1
        path.write_text(tb.replace('cached_compact #','cached_compact_swap #')+
            f'\nmodule tb_case; tb_asic #(.C({c}),.H({h})) top(); endmodule\n')
        cmd,env = build(work,lib,'tb_asic' if primary else 'tb_case',
                       ['sram_model.sv',*PE,'cached_pe.v','cached_pair.v','cluster_fused_pe.v',
                        'cached_compact.v','cached_compact_swap.v',str(path)])
        if primary:
            for mode in (0,1,2):
                for label in ('baseline','reuse'):
                    tensors = activation(work,n,h,label)
                    result = run(work,cmd,env,c,h,mode,[(n,label,0,0)],tensors,mode==0)
                    rows.extend(result)
                    if mode==0:
                        (OUT/f'compact_swap_{label}.vcd').write_bytes((work/'compact.vcd').read_bytes())
                        save(OUT/'compact_swap.csv',rows)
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
    for c in (*range(2,65),128,216):
        expected_words(c)
    rows = test(args.windows_library,4,1,True)
    rows.extend(test(args.windows_library,3,2,False))
    save(OUT/'compact_swap_checks.csv',rows)
