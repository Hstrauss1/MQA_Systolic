"""Check every lower score, every pass state, all SRAM traffic and the external result."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from check_cached import pack,unpack,build,software,check_numeric
from check_wave_control import inputs, OUT

RTL=['sram_model.sv','fp32_math.v','fp32_exp_pipe.v','systolic_scores.v',
     'interleaved_scores.v','fast_vpu.v','wave_banks.v','lean_upper.v','wave_array.v','tb_wave_array.sv']


def prepare(work,lib,n,h,l,w,barrier,stream=0,stripe=0):
    top=work/'top.sv'
    top.write_text(f'module top; tb_wave_array #(.N({n}),.H({h}),.L({l}),.W({w}),'
                   f'.BARRIER({barrier}),.QSTREAM({stream}),.STRIPE({int(stripe>0)}),.LEAN({int(stripe==2)})) t(); endmodule\n')
    return build(work,lib,'top',RTL+[str(top)])


def simulate(work,sim,n,h,source,stalls):
    q,k,v=inputs(n,h,source)
    with (work/'mesh.in').open('w') as f:
        print(stalls,0x12608a3b,file=f)
        for ki,vi in zip(k.reshape(-1,4),v.reshape(-1,4)):
            print(pack(ki),pack(vi),file=f)
        for qi in q.reshape(n,h,32,4).transpose(0,2,1,3).reshape(-1,h,4):
            print(pack(qi),file=f)
    command,env=sim
    # A suspended host may consume the wall-clock timeout while vvp is
    # stopped. Rerun only that fixture. The bench also bounds simulated time.
    for attempt in range(2):
        try:
            p=subprocess.run(command,cwd=work,env=env,text=True,capture_output=True,timeout=480)
            break
        except subprocess.TimeoutExpired:
            if attempt:
                raise
            print('Retrying interrupted simulation',source,stalls,flush=True)
    if p.returncode or 'PASS' not in p.stdout:
        raise RuntimeError((n,h,source,stalls,p.stdout[-1200:],p.stderr[-500:]))
    lines=[line.split() for line in (work/'mesh.out').read_text().splitlines()]
    return (q,k,v),lines


def verify(data,rows,n,h,l,w,barrier,stream,source,stalls,stripe=0):
    q,k,v=data
    ref={(a,i):software(q[i,a],k[:i+1+(i%2==0)],v[:i+1+(i%2==0)],1)[0]
         for a in range(h) for i in range(n)}
    starts={}
    scores=set()
    meta=set()
    commits=set()
    external=[]
    s=128//l
    b=128//w
    tail=131+h-1+21+b
    def exact(hexword,gold):
        got=unpack(hexword)
        if not np.array_equal(got.view('u4'),np.asarray(gold).reshape(-1).view('u4')):
            raise AssertionError((n,h,l,w,source,stalls,row,got,gold))
    for row in rows:
        kind=row[0]
        if kind=='Q':
            t,i,j=map(int,row[1:])
            assert (i,j) not in starts
            starts[i,j]=t
        elif kind in ('S','M','U'):
            t,a,i,j=map(int,row[1:5])
            base=j-j%2
            t0=starts[i,base]+131+a
            tag=(a,i,j)
            gold=ref[a,i]
            if kind=='S':
                assert tag not in scores and t==t0+j%2
                scores.add(tag)
                exact(row[5],gold[j,0])
            elif kind=='M':
                assert tag in scores and tag not in meta and t==t0+18 and j%2
                meta.add(tag)
                exact(row[5],gold[min(j,i),1])
                exact(row[6],gold[min(j,i),2])
            else:
                beat=int(row[5])
                assert tag in meta and 0<=beat<b and (tag,beat) not in commits and t==t0+21+beat
                commits.add((tag,beat))
                exact(row[6],gold[min(j,i),3+w*beat:3+w*(beat+1)])
        elif kind=='O':
            assert int(row[1])==len(external)
            external.append(row[2:])
        else:
            assert kind=='T'
    ordered=[(i,j) for j in range(0,n,2) for i in range(j,n)]
    slots=len(ordered)
    assert ordered==list(starts) and len(scores)==2*h*slots and len(meta)==h*slots
    assert len(commits)==b*h*slots and len(external)==33*n
    skipped=0
    for (i,j),(ni,nj) in zip(ordered,ordered[1:]):
        gap=s if j==nj else tail if barrier else max(s,128-(n-nj-1)*s)
        extra=starts[ni,nj]-starts[i,j]-gap
        assert extra==0 or (stream and nj==0 and extra>=0 and extra%s==0)
        skipped+=extra//s
    result=np.stack([np.column_stack([unpack(group[0][0]),unpack(group[0][1]),
                 np.concatenate([unpack(line[2]).reshape(h,4) for line in group[1:]],axis=1)])
                 for group in (external[33*i:33*(i+1)] for i in range(n))])
    _,error=check_numeric(result,q,k,v,1)
    digest=hashlib.sha256(result.astype('<f4').tobytes()).hexdigest()
    clocks,gaps,kr,qr,vr,ur,uw,misses=map(int,rows[-1][1:])
    assert skipped==misses
    assert (kr,qr,vr,ur,uw)==(64*slots if stripe else 32*n,32*slots*h,32*n*(n+1)//2,64*slots*h,64*slots*h)
    bubble=sum((tail-s if barrier else max(0,128-r*s)) for r in range(n-2,0,-2))
    compute=(slots-1)*s+tail+bubble
    io=97*n-(32*(n-1) if stream else 0)
    assert clocks==io+compute+gaps+misses*s and (stalls or gaps==0)
    if not stalls:
        assert misses*s==((n-1)*max(0,32-s) if stream else 0)
    rec=dict(source=source,tokens=n,heads=h,contexts=l,lanes=w,barrier=barrier,stream=stream,stalls=stalls,
             interval=s,cycles=clocks,compute=compute,io=io,waits=gaps,empty_slots=misses,turn_bubbles=bubble,
             visits=slots,lower_scores=len(scores),valid_updates=n*(n+1)*h//2,
             k_reads=kr,q_reads=qr,v_reads=vr,u_reads=ur,u_writes=uw,
             max_abs_error=error,output_sha256=digest)
    return rec


def group(config,lib,quick,stripe=0):
    n,h,l,w,barrier,stream=config
    real=(OUT.parent/'activations/source/baseline.npz').is_file()
    labels=['baseline','reuse'] if real else ['random']
    if quick:
        labels=labels[:1]
    elif (n,h) in ((8,2),(16,2)) and l in (4,16) and l==w and not barrier:
        labels+=['random','late','tie'] if real else ['late','tie']
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        sim=prepare(work,lib,*config,stripe=stripe)
        for source in labels:
            stress=source==labels[0] and not quick and not barrier
            for stalls in range(1+int(stress)):
                data,rows=simulate(work,sim,n,h,source,stalls)
                r=verify(data,rows,*config,source,stalls,stripe=stripe)
                results.append(r)
        print('PASS',config,'cycles',results[0]['cycles'],'trials',len(results),flush=True)
    return results


def run_all(lib,quick,jobs,stream):
    # The wider cases run first so errors at II=8 surface quickly.
    cases=[(n,h,l,w,0) for n,h in [(8,2),(16,2),(8,1),(16,1)]
           for l,w in [(16,16),(8,8),(4,4),(2,4),(1,4)]]
    cases+=[(n,2,l,w,1) for n in (8,16) for l,w in ((4,4),(16,16))]
    cases+=[(n,2,l,w,0) for n in (8,16) for l,w in ((4,8),(4,16),(8,16))]
    if stream:
        cases=[(n,h,l,w,0) for n,h in [(8,1),(8,2),(16,2),(16,1)]
               for l,w in [(4,4),(16,16),(8,8),(2,4),(1,4)]]
    cases=[c+(int(stream),) for c in cases]
    if quick:
        cases=[cases[i] for i in (0,1,2,4,6,13)]
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        runs=[pool.submit(group,c,lib,quick) for c in cases]
        rows=[r for run in runs for r in run.result()]
    control=OUT/'wave_control.csv'
    seen={}
    if control.is_file():
        with control.open() as f:
            for c in csv.DictReader(f):
                if c['stalls']=='0':
                    seen[c['source'],int(c['tokens']),int(c['heads'])]=c['serial_software_sha256']
    for r in rows:
        slot=r['source'],r['tokens'],r['heads']
        assert seen.setdefault(slot,r['output_sha256'])==r['output_sha256']
    name='wave_qstream' if stream else 'wave_array'
    if quick:
        name+='_quick'
    if not any(r['source']=='baseline' for r in rows):
        name+='_synthetic'
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'verified commands, worst FP64 error',max(r['max_abs_error'] for r in rows))


def long_window(lib,jobs):
    # Exercise sustained 16-way traffic after Q fill and for multiple
    # subsequent KV reloads. A 16-token command has only 14 rows on pass 2.
    cases=[(32,2,l,l,0,1) for l in (4,8,16)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows=[a[0] for a in pool.map(lambda c:group(c,lib,True),cases)]
    assert len({r['output_sha256'] for r in rows})==1
    suffix='' if rows[0]['source']=='baseline' else '_synthetic'
    with (OUT/('wave_long'+suffix+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check_stripe(lib,jobs,mode=1):
    # Repeat all stored L4 W4 rows, including reset, stalls, and the long pass.
    configs=[(n,h,4,4,b,s) for n,h in [(32,2),(8,1),(8,2),(16,1),(16,2)]
             for b,s in [(0,1),(0,0),(1,0)] if (n!=32 or s) and (not b or h==2)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows=[r for result in pool.map(lambda c:group(c,lib,c[0]==32,mode),configs) for r in result]
    keys=('tokens','heads','barrier','stream','source','stalls')
    def key(r):
        return tuple(str(r[k]) for k in keys)
    real=(OUT.parent/'activations/source/baseline.npz').exists()
    suffix='' if real else '_synthetic'
    if real:
        old={}
        for stem in ('wave_array','wave_qstream','wave_long'):
            with (OUT/(stem+'.csv')).open() as f:
                old.update({key(r):r for r in csv.DictReader(f) if r['contexts']==r['lanes']=='4'})
        assert len(old)==len(rows) and set(old)=={key(r) for r in rows}
        for row in rows:
            prior=old[key(row)]
            for k,v in row.items():
                if k!='k_reads':
                    assert str(v)==prior[k],(key(row),k,v,prior[k])
    with (OUT/(('wave_lean4' if mode==2 else 'wave_stripe4')+suffix+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('PASS',len(rows),'striped commands')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--windows-library',type=Path)
    cli.add_argument('--quick',action='store_true')
    cli.add_argument('--stream',action='store_true')
    cli.add_argument('--stripe',action='store_true')
    cli.add_argument('--long',action='store_true')
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('--lean',action='store_true')
    args=cli.parse_args()
    if args.lean:
        check_stripe(args.windows_library,args.jobs,2)
    elif args.stripe:
        check_stripe(args.windows_library,args.jobs)
    elif args.long:
        long_window(args.windows_library,args.jobs)
    else:
        run_all(args.windows_library,args.quick,args.jobs,args.stream)
