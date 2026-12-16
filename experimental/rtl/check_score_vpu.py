"""Independent finite-score check of the upper vector unit, with no Q or K."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_cached import build, pack
from check_long_accuracy import fixed_exp, recurrence


def make_cases():
    rng = np.random.default_rng(19076)
    cases,max_error = [],0.0
    chains = [[-1.0],[-2.0,-2.0,-3.0,-2.5,0.5,0.5,0.125],
              [91.0,-0.25,185.0,185.0,184.0],
              rng.normal(0,3,16),rng.uniform(-10,10,31)]
    for scores in chains:
        s = np.asarray(scores,dtype='<f4')
        vals = rng.normal(0,1,(len(s),128)).astype('<f2')
        vals[0,:4] = (0.0,2**-24,-2**-24,2**-14)
        high = np.maximum.accumulate(s)
        prev = np.r_[s[:1],high[:-1]]
        factors = fixed_exp(np.minimum(s,prev)-high)
        state = np.column_stack([high,recurrence(vals,s>prev,factors,np.float32)]).astype('<f4')
        for i,words in enumerate(state):
            weights = np.exp(s[:i+1].astype('f8')-float(high[i]))
            exact = weights @ vals[:i+1].astype('f8')/weights.sum()
            actual = words[2:].astype('f8')/words[1]
            np.testing.assert_allclose(actual,exact,rtol=1e-5,atol=5e-6)
            max_error = max(max_error,float(np.max(np.abs(actual-exact))))
            cases.append((i==0,s[i],state[i-1],vals[i],words))
    return cases,max_error


def exercise(lib,width,cases):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        tb = work/'top.sv'
        tb.write_text(f'module top; tb_score_vpu #(.LANES({width})) t(); endmodule\n')
        cmd,env = build(work,lib,'top',['fp32_math.v','fp32_exp_pipe.v','score_vpu.v',
                                      'tb_score_vpu.sv',str(tb)])
        with (work/'vpu.in').open('w') as f:
            print(len(cases),file=f)
            for first,s,old,v,new in cases:
                print(int(first),pack(s),pack(old[0]),pack(old[1]),pack(new[0]),pack(new[1]),file=f)
                for j in range(0,128,width):
                    lhs = 'x' if first else pack(old[2+j:2+j+width])
                    print(lhs,pack(v[j:j+width]),pack(new[2+j:2+j+width]),file=f)
        run = subprocess.run(cmd,cwd=work,env=env,capture_output=True,text=True,timeout=120)
        if run.returncode or run.stdout.count('PASS')!=2:
            raise RuntimeError((run.stdout,run.stderr))
        print(run.stdout.strip(),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    cases,error = make_cases()
    print('Single-precision model max normalized error vs FP64',error,flush=True)
    for width in (4,8,1,16):
        exercise(args.windows_library,width,cases)
