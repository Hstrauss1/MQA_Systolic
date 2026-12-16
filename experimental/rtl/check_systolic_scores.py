"""Bit-exact scores, registered hops and event timing for the lower mesh."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from check_icarus import run, standalone


def pack(words,bits=16):
    return sum(int(word)<<(bits*j) for j,word in enumerate(words))


def vectors(work,h,c):
    rng = np.random.default_rng(20261216+h*31+c)
    rows = []
    def idle(n=1,reset=0):
        rows.extend([[reset,0,0,0,0,0,0,0,0,0] for _ in range(n)])
    def feed(q,k,index,base,gaps=False,beats=128):
        for i in range(beats):
            if gaps and i in (1,64,126,127):
                idle(2)
            rows.append([0,1,index if not i else 0xaaaa,base if not i else 0x1234,
                         pack(q[:,i].view(np.uint16)),pack(k[:,i].view(np.uint16)),0,0,0,0])
        return len(rows)-1
    events = []
    idle(reset=1)
    # Abort one partial dot and one fully-fed dot still in the pipeline.
    ones = np.ones((h,128),np.float16)
    keys = np.ones((c,128),np.float16)
    for count in (83,128):
        feed(ones,keys,0,0,beats=count)
        idle(reset=1)
        idle(h+c+5)
    for case in range(12):
        q = rng.standard_normal((h,128)).astype(np.float16)
        k = rng.standard_normal((c,128)).astype(np.float16)
        if case==0:
            q,k = ones,keys
        if case==1:
            q[:,::2],q[:,1::2] = 65504,-65504
            k[:] = np.float16(1)
        if case==2:
            q[:] = np.float16(2**-24)
            k[:] = np.float16(-2)
        if case==3:
            q.fill(0)
            q[:,-1] = np.arange(h)+1
        if case in (4,9):
            idle(19)
        # Exercise query-index reuse across tiles, causal diagonals,
        # all-masked candidate scores and the very last representable key.
        if case<4:
            index,base = ((0,0),(0,c),(65535,65536-c),(c-1,0))[case]
        else:
            index,base = 20+case,(case//3)*c+11
        last = feed(q,k,index,base,gaps=case in (5,10))
        # Separate binary32 multiply and left-to-right add, no reduction tree.
        dot = np.zeros((h,c),np.float32)
        for i in range(128):
            dot += q[:,i,None].astype(np.float32)*k[None,:,i].astype(np.float32)
        values = (dot*np.float32(128**-0.5)).view(np.uint32)
        for y in range(h):
            for x in range(c):
                events.append((last+3+y+x,y*c+x,index,base+x,int(values[y,x])))
    idle(h+c+12)
    for time,cell,query,key,value in events:
        row = rows[time]
        assert not row[6]>>cell & 1
        row[6] |= 1<<cell
        row[7] |= query<<(16*cell)
        row[8] |= key<<(16*cell)
        row[9] |= value<<(32*cell)
    with (work/'stimulus.txt').open('w',encoding='ascii') as f:
        print(len(rows),file=f)
        for row in rows:
            print(*(format(v,'x') for v in row),file=f)
    return len(events)


def check(prefix,h,c):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        expected = vectors(work,h,c)
        wrapper = work/'root.sv'
        wrapper.write_text(f'module mesh_test; tb_systolic_scores #(.H({h}),.C({c})) tb(); endmodule\n',
                           encoding='ascii')
        target = work/'test.vvp'
        files = ['fp32_math.v','systolic_scores.v','tb_systolic_scores.sv',wrapper]
        if prefix:
            vvp,env = standalone(prefix.resolve(),work,target,'mesh_test',files)
        else:
            run('iverilog','-g2012','-Wall','-s','mesh_test','-o',target,*files)
            vvp,env = 'vvp',None
        proc = subprocess.run([vvp,target],cwd=work,env=env,text=True,stdout=subprocess.PIPE)
        print(proc.stdout,end='')
        proc.check_returncode()
        assert f'PASS {expected} tagged scores H={h} C={c}' in proc.stdout


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    for h,c in ((2,2),(2,4),(1,1),(3,2)):
        check(args.windows_library,h,c)
