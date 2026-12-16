"""Audit a fixed two-tile pairing against dense, FP32 and sequential cached RTL."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import CONFIGS, OUT, PE, build, check_numeric, state, vectors, write_inputs


def test(name, s, lib, roll=False):
    w,h,c,n,f = cfg = CONFIGS[name]
    assert n==2*c
    jobs = [(n,'random',1,a) for a in (1,2,3)]
    jobs += [(n,'random',stall,0) for stall in (0,1,2)] + [(n,'late',0,0),(n,'tie',2,0)]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        wrapper = work/'wrapper.sv'
        wrapper.write_text(f'module tb_case; tb_cached_pair #(.W({w}),.H({h}),.C({c}),'
                           f'.N({n}),.F({f}),.S({s})) test(); endmodule\n')
        defines = work/'mode.sv'
        defines.write_text("`define ROLL_CHECK\n" if roll else "\n")
        module = "cached_roll.v" if roll else "cached_pair.v"
        command,env = build(work,lib,'tb_case',['sram_model.sv',*PE,'cached_pe.v',
                             'cached_store.v',module,str(defines),'tb_cached_pair.sv',str(wrapper)])
        write_inputs(work/'cached.in',cfg,jobs)
        res = subprocess.run(command,cwd=work,env=env,text=True,capture_output=True,timeout=600)
        if res.returncode or 'PASS' not in res.stdout:
            raise RuntimeError((name,s,res.stdout,res.stderr))
        lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    ii = 15+w+384//w
    for job,(length,case,stalls,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(job)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        states = {}
        for i in (range(n) if roll else [*range(c),*reversed(range(c,n))]):
            assert line[:2]==['R',str(i)] and len(line)==36
            states[i] = state(line[2:],h,4)
            line = next(lines)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,late,active = map(int,line[1:])
        assert kv==n*(128//f) and steps==(3*c if roll else n+2) and mixed==(0 if roll else c-2)
        assert active==h*n*(n+1)//2
        assert cycles==kv+c*(128//w)+(128//w+66 if roll else c*33)+1+steps*ii+kw+outside+late
        assert stalls or kw+qw+ow+late+outside==0
        assert stalls!=2 or late>0
        actual = np.stack([states[i] for i in range(n)])
        raw, norm = check_numeric(actual,*vectors(n,h,case),w)
        rows.append(dict(
            design=name, relay='rolling' if roll else 'sram' if s else 'ff', lanes=w, heads=h, positions=c,
            tokens=n, pairs_per_beat=f, case=case, stalls=stalls, key_steps=steps,
            two_stream_slots=mixed, interval=ii, kv_cycles=kv, initial_q_cycles=c*(128//w),
            prime_cycles=1, compute_cycles=steps*ii, boundary_cycles=128//w+33 if roll else 0, final_output_cycles=33 if roll else c*33,
            kv_wait=kw, q_wait=qw, out_wait=ow, outside_q_or_out_wait=outside, turnover_extension=late,
            cycles=cycles, active_head_keys=active, max_abs_raw=raw, max_abs_normalized=norm,
            state_words=actual.size, state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
    assert next(lines,None) is None
    assert len({row['state_sha256'] for row in rows if row['case']=='random'})==1
    print(f'PASS {name} {rows[0]["relay"]}: {len(rows)} prompts + 3 aborts, '
          f'{rows[0]["cycles"]} clocks, max normalized error '
          f'{max(r["max_abs_normalized"] for r in rows):.3g}',flush=True)
    return rows


def compare(rows):
    with (OUT/'runs.csv').open() as fd:
        baseline = {(r['design'],r['case']):r for r in csv.DictReader(fd)
                    if r['tokens']==r['max_n'] and r['stalls']=='0'}
    previous = {}
    for row in rows:
        name,case = row['design'],row['case']
        original = baseline[name,'random']
        n,w,c = row['tokens'],row['lanes'],row['positions']
        if (name,case) in baseline:
            assert baseline[name,case]['state_sha256']==row['state_sha256']
        key = (name,case,row['stalls'],row['relay']=='rolling')
        assert previous.setdefault(key,(row['state_sha256'],row['cycles'])) == (
                                        row['state_sha256'],row['cycles'])
        if not row['stalls']:
            total = int(original['cycles'])
            if row['relay']=='rolling':
                assert total-row['cycles']==1+(c-1)*(128//w+66)
            else:
                assert total-row['cycles']==(c-2)*row['interval']+1+c*(128//w+33)
        row['baseline_unstalled_cycles'] = int(original['cycles'])
        row['baseline_payload_checked'] = int((name,case) in baseline)
    contents = {}
    for row in rows:
        key = row['design'], row['case']
        assert contents.setdefault(key, row['state_sha256']) == row['state_sha256']
    with (OUT/'paired.csv').open('w',newline='') as fd:
        writer = csv.DictWriter(fd,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    names = ['b4','p4','b8','p8']
    parser.add_argument('--design',nargs='+',choices=names,help='Subset only, skip writing aggregate CSV')
    args = parser.parse_args()
    rows = []
    for name in args.design or names:
        rows.extend(test(name,0,args.windows_library,roll=True))
    for name in args.design or names:
        for s in (1,0):
            rows.extend(test(name,s,args.windows_library))
    if not args.design:
        compare(rows)
