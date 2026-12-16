"""Icarus oracle for staggered serial MQA score meshes and lane conflicts."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from check_icarus import run, standalone


def packed(values):
    return int.from_bytes(values.astype('<f2').tobytes(),'little')


def build(work,h,c,lanes):
    rng = np.random.default_rng(20261216+lanes)
    ii = 128//lanes
    rows = []
    checked = 0

    def at(t):
        while len(rows)<=t:
            rows.append([0]*11)
        return rows[t]

    def vector(lane,start,index,base,q,k,holes=(),abort=False):
        nonlocal checked
        t = start
        for i in range(128):
            while t in holes:
                t += 1
            row = at(t)
            assert not row[1] & (1<<lane)
            row[1] |= 1<<lane
            # Only the first accepted beat may determine the two tags.
            row[2] |= (index if not i else 0xffff)<<(16*lane)
            row[3] |= (base if not i else 0xdead)<<(16*lane)
            row[4] |= packed(q[:,i])<<(16*h*lane)
            row[5] |= packed(k[:,i])<<(16*c*lane)
            t += 1
        if abort:
            return
        dot = np.zeros((h,c),dtype=np.float32)
        for i in range(128):
            prod = q[:,i,None].astype(np.float32)*k[None,:,i].astype(np.float32)
            dot = np.add(dot,prod,dtype=np.float32)
        bits = (dot*np.float32(1/np.sqrt(128))).view(np.uint32)
        for y in range(h):
            for x in range(c):
                j = y*c+x
                row = at(t+2+y+x)
                assert not row[6] & (1<<j)
                row[6] |= 1<<j
                row[7] |= index<<(16*j)
                row[8] |= (base+x)<<(16*j)
                row[9] |= int(bits[y,x])<<(32*j)
                row[10] |= 1<<(lane*h*c+j)
                checked += 1

    def random(width):
        return rng.standard_normal((width,128)).astype(np.float16)

    at(0)[0] = 1
    # Flush a fully-fed lane while its final product is still in flight.
    # Other lanes are at staggered points inside incomplete queries.
    for lane in range(lanes):
        vector(lane,1+lane*ii,0,0,random(h),random(c),abort=True)
    del rows[129:]
    at(129)[0] = 1
    first = 134
    key = random(c)
    # Reuse one tile across the first two rotations. Change tiles at the
    # next lane turnover without inserting a global drain.
    for i in range(3*lanes+1):
        q = random(h)
        if i==0:
            q[:] = np.float16(2**-24)
        elif i==1:
            q.fill(0)
            q[:,-1] = np.arange(1,h+1)
        if i==2*lanes:
            key = random(c)
        vector(i%lanes,first+i*ii,i,0 if i<2*lanes else 65536-c,q,key)
    # A second legal phase pattern stresses mixed-lane events at different
    # cells on one clock. Never ask two lanes to drive the same cell.
    first = len(rows)+5
    for lane in range(lanes):
        vector(lane,first+lane,100+lane,50+lane,random(h),random(c))
    # Mid-vector gaps on a subset of lanes, with a sparse final phase.
    first = len(rows)+9
    for lane in range(lanes):
        start = first+lane*ii
        holes = (start+5,start+6,start+129) if lane%2==0 else ()
        vector(lane,start,200+lane,300+lane,random(h),random(c),holes)
    at(len(rows)+h+c+8)
    with (work/'vectors.txt').open('w',encoding='ascii') as stream:
        print(len(rows),file=stream)
        for row in rows:
            print(*(format(num,'x') for num in row),file=stream)
    return checked


def check(prefix,lanes,h=2,c=2):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        expected = build(work,h,c,lanes)
        top = 'interleaved_test'
        cfg = work/'top.sv'
        cfg.write_text(f'module {top}; tb_interleaved_scores #(.H({h}),.C({c}),.L({lanes})) tb(); endmodule\n',
                       encoding='ascii')
        files = ['fp32_math.v','systolic_scores.v','interleaved_scores.v',
                 'tb_interleaved_scores.sv',cfg]
        target = work/'test.vvp'
        if prefix:
            vvp,env = standalone(prefix.resolve(),work,target,top,files)
        else:
            run('iverilog','-g2012','-Wall','-s',top,'-o',target,*files)
            vvp,env = 'vvp',None
        def simulate(*args):
            return subprocess.run([vvp,target,*args],cwd=work,env=env,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        proc = simulate()
        print(proc.stdout,end='',flush=True)
        proc.check_returncode()
        assert f'PASS H={h} C={c} L={lanes} scores={expected} ' in proc.stdout
        if lanes>1:
            negative = simulate('+collision')
            if negative.returncode==0 or 'interleaved_scores collision at cell 0' not in negative.stdout:
                raise RuntimeError(negative.stdout)
            print('PASS intentional same-cell conflict rejected',flush=True)
        return expected


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    scores = sum(check(args.windows_library,l) for l in (1,2,4,8,16))
    print('PASS',scores,'tagged FP32 scores')
