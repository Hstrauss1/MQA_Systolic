"""Compare fast and serialized upper units on the same pre-scaled scores."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_cached import build, pack
from check_score_vpu import make_cases


def stimuli():
    regular,error = make_cases()
    # Shuffle input states so neighboring operations are independent.
    # Include all combinations of adjacent first and continuation flags.
    rng = np.random.default_rng(98135)
    cases = [regular[i] for i in rng.permutation(len(regular))]
    cases += [regular[0],regular[1],regular[2],regular[0]]
    # Extra cases exercise signed zero, signed FP32 subnormal old state,
    # identity multiplication, and exact cancellation. The common arithmetic
    # flushes old FP32 subnormals to signed zero before addition.
    for rising in (False,True):
        old = np.zeros(130,dtype='<f4')
        old[0] = 0 if rising else 1
        old[1] = 1
        old[2:] = np.resize(np.array([0.,-0.,1.e-42,-1.e-42,1.,-1.,1.,-1.],dtype='<f4'),128)
        values = np.resize(np.array([-0.,-0.,-0.,-0.,-1.,1.,1.,-1.],dtype='<f2'),128)
        new = np.zeros(130,dtype='<f4')
        # At a gap of 256 the non-unit factor is exactly zero.
        score = np.float32(256 if rising else -255)
        new[0] = max(old[0],score)
        new[1] = 1
        cleaned = old[2:]*np.float32(1)
        cleaned[np.abs(cleaned)<np.finfo('f4').tiny] *= np.float32(0)
        new[2:] = (cleaned*np.float32(not rising)+
                   values.astype('f4')*np.float32(rising))
        cases.append((False,score,old,values,new))
    equal = cases[-1]
    old,v = equal[2],equal[3]
    new = np.zeros(130,dtype='<f4')
    new[:2] = (0.,2.)
    new[2:] = cleaned+v.astype('f4')
    cases.append((False,np.float32(0),old,v,new))
    return cases,error


def exercise(lib,width,cases,reference=False):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        unit = 'score_vpu' if reference else 'fast_vpu'
        top = work/'top.sv'
        top.write_text(f'module top; tb_{unit} #(.LANES({width})) t(); endmodule\n')
        cmd,env = build(work,lib,'top',['fp32_math.v','fp32_exp_pipe.v',
                                     unit+'.v','tb_'+unit+'.sv',str(top)])
        with (work/'vpu.in').open('w') as f:
            print(len(cases),file=f)
            for first,s,old,v,new in cases:
                print(int(first),pack(s),pack(old[0]),pack(old[1]),pack(new[0]),pack(new[1]),file=f)
                for j in range(0,128,width):
                    lhs = 'x' if first else pack(old[2+j:2+j+width])
                    print(lhs,pack(v[j:j+width]),pack(new[2+j:2+j+width]),file=f)
        p = subprocess.run(cmd,cwd=work,env=env,capture_output=True,text=True,timeout=120)
        if p.returncode or p.stdout.count('PASS')!=2:
            raise RuntimeError((p.stdout,p.stderr))
        print(unit,p.stdout.strip(),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    cases,error = stimuli()
    print('Regular fixtures: max normalized error vs FP64',error,flush=True)
    for width in (16,4,8):
        exercise(args.windows_library,width,cases)
        exercise(args.windows_library,width,cases,True)
