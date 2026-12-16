"""Check short-first paired causal attention across an arbitrary number of tiles."""
from pathlib import Path
import argparse
import hashlib
import tempfile
import subprocess

import numpy as np
from check_cached import PE, OUT, build, check_numeric, save, state, vectors, write_inputs

# W H C N F
DESIGNS = {'e4':(4,1,4,16,4), 'o8':(8,1,3,13,8), 'o4':(4,2,3,12,16)}


def plan(n,c,roll=False):
    """Schedule each query's consecutive keys independently of the RTL."""
    blocks = [list(range(max(0,t-c),t)) for t in reversed(range(n,0,-c))]
    loads, outputs, slots = [], [], []
    if roll:
        for block in blocks:
            for t in range(block[-1]+1):
                keys = [-1]*c
                for query in block:
                    if t<=query:
                        keys[query%c] = t
                slots.append([block[0],len(block),0,t,t,-1,*keys])
        return list(range(n)),list(range(n)),slots,[1]*len(blocks),0
    pairs = len(blocks)//2
    widths = []
    odd = len(blocks)%2
    groups = [(blocks[0],[])] if odd else []
    groups.extend((blocks[i],blocks[i+1][::-1]) for i in range(odd,len(blocks),2))
    for up,down in groups:
        base = up[0]
        span = max(len(up),len(down))
        widths.append(span)
        loads += up+down[len(up):]+down[:len(up)]
        outputs += up+down
        # Each PE consumes its prefix in order, with one intervening
        # turnover slot. Rows absent from a short first tile stay idle.
        dur = down[0]+1+base+2 if down else up[-1]+1
        rows = [[-1]*c for _ in range(dur)]
        for j,q in enumerate(up):
            for k in range(q+1):
                rows[k][j] = k
        for j,q in enumerate(down):
            for k in range(q+1):
                rows[base+2+j+k][j] = k
        lead = int(base%2==0)
        for t,keys in enumerate(rows):
            a = t if t<=up[-1] else -1
            b = t-(base+2)+lead
            if not down or b<0 or b>down[0]:
                b = -1
            if a>=0 and b>=0:
                assert a%2!=b%2
            slots.append([base,len(up),int(bool(down)),t,a,b,*keys])
    assert sorted(outputs)==sorted(loads)==list(range(n))
    assert sum(k>=0 for row in slots for k in row[6:])==n*(n+1)//2
    return loads,outputs,slots,widths,pairs


def write_plan(path,c,jobs,roll):
    with path.open('w') as f:
        for n,*_ in jobs:
            inputs,outputs,slots,_,_ = plan(n,c,roll)
            print(len(slots),file=f)
            for a,b in zip(inputs,outputs):
                print(a,b,file=f)
            for desc in slots:
                print(*desc,file=f)


def test(name,lib,roll,tails=False):
    w,h,c,n,f = cfg = DESIGNS[name]
    jobs = [(2*c,'random',1,j) for j in (1,2,3)]
    jobs += [(4*c,'random',0,0), (3*c+1,'random',2,0), (3*c,'late',0,0),
             (2*c+1,'random',0,0), (2*c,'random',0,0), (1,'tie',0,0)]
    if n>4*c:
        jobs.append((n,'random',1,0))
    if tails:
        jobs = [(3*c+j,'random',0,0) for j in (1,2)]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        wrapper = work/'wrapper.sv'
        wrapper.write_text(f'module tb_case; tb_cached_many #(.W({w}),.H({h}),.C({c}),'
                           f'.N({n}),.F({f})) test(); endmodule\n')
        defines = work/'mode.sv'
        defines.write_text("`define ROLL_MANY\n" if roll else "\n")
        module = "cached_many_roll.v" if roll else "cached_many.v"
        command,env = build(work,lib,'tb_case',['sram_model.sv',*PE,'cached_pe.v',
                        'cached_store.v','cached_pair.v',module,str(defines),'tb_cached_many.sv',str(wrapper)])
        write_inputs(work/'cached.in',cfg,jobs)
        write_plan(work/'plan.in',c,jobs,roll)
        # The testbench includes its own cycle watchdog.
        proc = subprocess.run(command,cwd=work,env=env,text=True,capture_output=True)
        if proc.returncode or 'PASS' not in proc.stdout:
            raise RuntimeError((name,proc.stdout,proc.stderr,(work/'cached.out').read_text()[-190:]))
        lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for job,(length,case,stalls,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(job)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        inputs,outputs,slots,widths,pairs = plan(length,c,roll)
        states = {}
        for i in outputs:
            assert line[:2]==['R',str(i)] and len(line)==36
            states[i] = state(line[2:],h,4)
            line = next(lines)
        actual = np.stack([states[i] for i in range(length)])
        raw,norm = check_numeric(actual,*vectors(length,h,case),w)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,late,active,load,drain,primes,staged,masked = map(int,line[1:])
        assert steps==len(slots) and primes==(1 if roll else len(widths))
        loaded = min(length,c)+len(widths)-1 if roll else sum(widths)
        assert load==loaded*(128//w) and drain==sum(widths)*33
        assert mixed==sum(row[4]>=0 and row[5]>=0 for row in slots)
        assert staged==sum(row[5]>=0 and row[0]%2==0 for row in slots)
        assert masked==sum(max(row[6:])<0 for row in slots)
        assert active==h*length*(length+1)//2 and kv==length*(128//f)
        ii = 15+w+384//w
        cost = kv+load+primes+steps*ii+drain
        assert cycles==cost+kw+outside+late
        assert stalls or kw+qw+ow+outside+late==0
        assert stalls!=2 or late>0
        macro = (f//2)*sum((depth*(128//f)+31)//32 for depth in ((n+1)//2,n//2))
        if roll:
            macro = (f//2)*((n*(128//f)+31)//32)
        rows.append(dict(mode="rolling" if roll else "paired",design=name,lanes=w,heads=h,positions=c,max_n=n,pairs_per_beat=f,
            tokens=length,case=case,stalls=stalls,pairs=pairs,prime_cycles=primes,
            key_steps=steps,masked_slots=masked,two_stream_slots=mixed,staged_keys=staged,
            interval=ii,kv_cycles=kv,initial_q_cycles=load,compute_cycles=steps*ii,
            final_output_cycles=drain,kv_wait=kw,q_wait=qw,out_wait=ow,outside_q_or_out_wait=outside,
            turnover_extension=late,unstalled_cycles=cost,cycles=cycles,active_head_keys=active,
            cache_macros=macro,local_macros=h*c*(3 if w==4 else 4),relay_macros=0 if roll else c*(w//2),
            max_abs_raw=raw,max_abs_normalized=norm,state_words=actual.size,
            state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
    assert next(lines,None) is None
    print(f'PASS {name} {rows[0]["mode"]}: {len(rows)} commands + {len(jobs)-len(rows)} aborts, '
          f'{rows[0]["cycles"]} clocks at n={rows[0]["tokens"]}, '
          f'max normalized error {max(r["max_abs_normalized"] for r in rows):.3g}',flush=True)
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--design',choices=DESIGNS,nargs='+')
    parser.add_argument("--only",choices=["rolling","paired"])
    parser.add_argument("--tails",action="store_true",help="Unstalled one- and two-position leading tiles")
    args = parser.parse_args()
    parser_mode = args.only
    rows = []
    for name in args.design or DESIGNS:
        prior = {}
        for roll in ([True,False] if not parser_mode else [parser_mode=="rolling"]):
            new = test(name,args.windows_library,roll,args.tails)
            for row in new:
                key = row['tokens'],row['case']
                assert prior.setdefault(key,row['state_sha256'])==row['state_sha256']
            rows.extend(new)
    if not args.design and not parser_mode:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/('many_tails.csv' if args.tails else 'many.csv'),rows)
