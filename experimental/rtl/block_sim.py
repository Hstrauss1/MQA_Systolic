"""Simulate complete one-head attention rows. Run block_audit.py afterwards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time

from check_icarus import HERE, run, standalone
from check_long_sim import fixture_hash, stream
import numpy as np

OUT = HERE.parents[1]/'results'/'blockwise'
FILES = ['fp32_math.v','fp32_exp.v','fp32_exp_pipe.v','attention_pe.v',
         'block_attention_pe.v','tb_block_attention_pe.sv']
# name, length, stalls, consecutive rows, reset while merging
EDGES = [('normal',1,1,2,1),('equal_logits',32,0,1,0),
         ('late_max_stalls',33,1,2,1),('normal',65,0,2,0),
         ('cancel_c4',64,0,1,0),('cancel_c8',64,0,1,0)]
LONG = [('tiny_tail',4096,0,1,0),('rising_max',8192,0,1,0),
        ('normal',1024,0,1,0)]
CONFIGS = {'c4':(4,32),'c8':(8,32),'b1':(4,1),'b7':(4,7)}


def digest():
    h=hashlib.sha256()
    for fname in FILES:
        h.update((HERE/fname).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def path(mode,name,n):
    return OUT/f'{mode}_{name}_{n}.npz'


def simulate(mode, cases, lib):
    signature=digest()
    with tempfile.TemporaryDirectory() as temp:
        work=Path(temp)
        target=work/'test.vvp'
        top='tb_block_'+mode
        if lib:
            exe,env=standalone(lib.resolve(),work,target,top,FILES)
        else:
            run('iverilog','-g2012','-s',top,'-o',target,*FILES)
            exe,env='vvp',None
        for name,n,stalls,rows,abort in cases:
            q,k,v=stream(name,n)
            with (work/'block.in').open('w',encoding='ascii',newline='\n') as f:
                f.write(f'{n} {stalls} {rows} {abort}\n')
                for _ in range(rows):
                    f.write(q.tobytes()[::-1].hex()+'\n')
                    for kk,vv in zip(k,v):
                        f.write(kk.tobytes()[::-1].hex()+' '+vv.tobytes()[::-1].hex()+'\n')
            print('START',mode,name,n,flush=True)
            start=time.monotonic()
            subprocess.run([exe,target],cwd=work,env=env,timeout=1800,check=True)
            lines=[s.split() for s in (work/'block.out').read_text().splitlines()]
            b=CONFIGS[mode][1]
            if ''.join(x[0] for x in lines) != ('B'*((n+b-1)//b)+'OT')*rows:
                raise RuntimeError(f"unexpected record count for {mode}/{name}/{n}")
            data=np.array([[int(w,16) for w in x[2:]] for x in lines if x[0]!='T'],dtype='u4')
            ticks=np.array([int(x[1]) for x in lines],dtype='i8')
            np.savez_compressed(path(mode,name,n),data=data,ticks=ticks,rtl=signature,
                                fixture=fixture_hash(q,k,v,stalls))
            print('SAVED',mode,name,n,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path)
    parser.add_argument('--modes',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    parser.add_argument('--edges-only',action='store_true')
    parser.add_argument('--jobs',type=int,choices=(1,2),default=2)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        work=[pool.submit(simulate,m,EDGES if args.edges_only or m[0]=='b' else EDGES+LONG,
                          args.windows_library) for m in dict.fromkeys(args.modes)]
        for future in work:
            future.result()
