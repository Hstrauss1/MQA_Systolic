"""End-to-end checks of both attention PEs against independent dense attention."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_icarus import HERE, run, standalone

OUT = HERE.parents[1]/'results'/'pe'


def vectors():
    rng = np.random.default_rng(2323)
    for name, n in [('singleton',1), ('ties',7), ('late_max',17), ('negative',9),
                    ('half_subnormal',3), ('extreme',4), ('random',65), ('random_tail',33)]:
        q = rng.normal(size=128).astype('f2')
        k,v = rng.normal(size=(2,n,128)).astype('f2')
        if name == 'ties':
            k.fill(0)
        if name == 'late_max':
            q.fill(1)
            k[-1].fill(16)
        if name == 'negative':
            q.fill(1)
            k = -np.abs(k)
        if name == 'half_subnormal':
            q.fill(2**-24)
            k.fill(32768)
            v[:,0] = -2**-24
        if name == 'extreme':
            q.fill(2)
            k[0].fill(-65504)
            k[-1].fill(65504)
        for stall in (0,1):
            yield name, stall, q, k, v


def compile_pe(work, p, lib):
    inputs = ['fp32_math.v','fp32_exp.v','fp32_exp_pipe.v',
              'attention_pe.v','tb_attention_pe.sv']
    target = work/'sim.vvp'
    top = 'tb_'+p
    if lib:
        vvp, env = standalone(lib.resolve(), work, target, top, inputs)
    else:
        run('iverilog','-g2012','-s',top,'-o',target,*inputs)
        vvp, env = 'vvp',None
    return [vvp,target],env


def evaluate(work, p, lib, width=1, dots=1):
    command,env=compile_pe(work,p,lib)
    subprocess.run(command, cwd=work,env=env,check=True,timeout=300)
    lines = (work/'pe.out').read_text().splitlines()
    assert len(lines)==sum(len(k) for _,_,_,k,_ in vectors())
    data = np.array([[int(x,16) for x in line.split()[1:]] for line in lines],
                    dtype=np.uint32).view('f4')
    ticks = np.array([int(line.split()[0]) for line in lines])
    assert data.shape==(len(lines),131) and np.isfinite(data).all()
    index = 0
    rows = []
    for name, stall, q, k, v in vectors():
        n = len(k)
        current = data[index:index+n]
        cycles = ticks[index:index+n]
        if stall:
            np.testing.assert_array_equal(current, data[index-n:index])
        else:
            expected_cycles = 14 + 128//dots + dots-1 + 384//width - 5*(p=='direct')
            if p.startswith('c'):
                expected_cycles -= 128//width-1
            assert np.all(cycles == expected_cycles), cycles
        index += n
        # Check every emitted prefix, including the unnormalized state. The
        # reference is a dense triangular matrix, independent of online updates.
        scores = k.astype('f8') @ q.astype('f8') / np.sqrt(128.)
        products = (k.astype('f4') * q.astype('f4')).reshape(n,128//dots,dots)
        partial = np.cumsum(products,axis=1,dtype='f4')[:,-1,:]
        serial = np.cumsum(partial,axis=1,dtype='f4')[:,-1]*np.float32(1/np.sqrt(128))
        np.testing.assert_array_equal(current[:,0],serial)
        high = np.maximum.accumulate(scores)
        valid = np.tri(n,dtype=bool)
        weights = np.exp(np.where(valid,scores[None,:]-high[:,None],-np.inf))
        denom = weights.sum(1)
        numer = weights @ v.astype('f8')
        expected = np.column_stack([scores,high,denom,numer])
        np.testing.assert_allclose(current, expected, rtol=2e-5, atol=3e-5)
        normalized = current[:,3:].astype('f8')/current[:,2:3]
        golden = numer/denom[:,None]
        np.testing.assert_allclose(normalized,golden,atol=5e-6,rtol=1e-5)
        rows.append(dict(mode=p,case=name,stalls=stall,tokens=n,
                         mean_cycles=cycles.mean(),max_abs_normalized=abs(normalized-golden).max(),
                         max_abs_score=abs(current[:,0]-scores).max(),
                         max_abs_denom=abs(current[:,2]-denom).max(),
                         max_abs_numer=abs(current[:,3:]-numer).max()))
    return data,rows


def write_vectors(work):
    with (work/'pe.in').open('w') as f:
        print(sum(len(k) for _,_,_,k,_ in vectors()),file=f)
        for _, stall,q,k,v in vectors():
            for j in range(len(k)):
                print(int(j==0),stall,file=f)
                for triple in zip(q.view('u2'),k[j].view('u2'),v[j].view('u2')):
                    print('%04x %04x %04x'%triple,file=f)


def main(lib):
    OUT.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_vectors(work)
        a,rows = evaluate(work,'pipe',lib)
        b,other = evaluate(work,'direct',lib)
        np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
        rows.extend(other)
    with (OUT/'numerics.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('Both PE variants agree bit for bit. Max normalized error',
          max(r['max_abs_normalized'] for r in rows))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--windows-library',type=Path)
    main(cli.parse_args().windows_library)
