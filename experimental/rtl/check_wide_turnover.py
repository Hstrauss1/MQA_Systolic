"""One-head W8 turnover, independent backpressure and deinterleaved states."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from check_cached import build, PE, vectors, pack, unpack, software

BASE = Path(__file__).resolve().parents[2]/'results'
MODES = ('full_rate','output_stalls','q_and_output_stalls','long_hold','late_command')


def jobs(real):
    for abort in (7,90,128,175,232,260):
        yield 'random', (2,3,1), 3, abort
    tests = [('random',(1,2,3,4,5)),('tie',(4,1,1,2)),('late',(1,2,3,4)),
             ('random',(4,1,3,2)),('random',(1,1,1)),('random',(1,))]
    if real:
        tests.extend((src,(4,1,3,2)) for src in ('baseline','reuse'))
    for case,lengths in tests:
        for mode in range(len(MODES)):
            yield case,lengths,mode,0


def samples(case,lengths):
    n = len(lengths)
    if case in ('baseline','reuse'):
        with np.load(BASE/'activations/source'/(case+'.npz')) as a:
            return a['q'][0,-n:][np.array(lengths)-1],a['k'][-n:],a['v'][-n:]
    q,k,v = vectors(n,1,case)
    return q[:,0],k,v


def check(work,cmd,env,tests):
    with (work/'wide.in').open('w') as f:
        print(len(tests),file=f)
        for case,lengths,mode,abort in tests:
            print(len(lengths),mode,abort,*lengths,file=f)
            for beats in zip(*(a.reshape(-1,8) for a in samples(case,lengths))):
                print(*map(pack,beats),file=f)
    subprocess.run(cmd,cwd=work,env=env,check=True,timeout=300)
    rows = []
    lines = iter(line.split() for line in (work/'wide.out').read_text().splitlines())
    for i,(case,lengths,mode,abort) in enumerate(tests):
        assert next(lines)==['BEGIN',str(i)]
        if abort:
            while (line:=next(lines))[0]!='ABORT':
                assert line[0] in ('H','U')
            assert int(line[1])==abort
            continue
        q,k,v = samples(case,lengths)
        all_words = np.empty((len(lengths),130),dtype='<f4')
        norm_err = raw_err = 0.
        for j,end in enumerate(lengths):
            a = all_words[j]
            line = next(lines)
            assert line[:2]==['H',str(j)]
            a[:2] = np.concatenate([unpack(x) for x in line[2:]])
            for index in [*range(1,32,2),*range(0,32,2)]:
                tag,word,bits = next(lines)
                assert tag=='U' and int(word)==index
                a[2+4*index:6+4*index] = unpack(bits)
            exact = software(q[j],k[:end],v[:end],8)[0][-1,1:]
            np.testing.assert_array_equal(a.view('u4'),exact.view('u4'))
            logits = k[:end].astype('f8')@q[j].astype('f8')/np.sqrt(128)
            weights = np.exp(logits-max(logits))
            ref = np.r_[max(logits),sum(weights),weights@v[:end].astype('f8')]
            norm = a[2:].astype('f8')/a[1]
            np.testing.assert_allclose(norm,ref[2:]/ref[1],rtol=1e-5,atol=5e-6)
            norm_err = max(norm_err,np.max(abs(norm-ref[2:]/ref[1])))
            raw_err = max(raw_err,np.max(abs(a-ref)))
        line = next(lines)
        assert line[0]=='T'
        ticks,keys,holds,waits,overlap,first = map(int,line[1:])
        assert keys==sum(lengths)
        if not mode:
            assert ticks==16+keys*71+33 and first==16 and holds==waits==0
            assert overlap==16*(len(lengths)-1)
        if mode==3 and len(lengths)>1:
            assert waits>0 and holds>=100
        digest = hashlib.sha256(all_words.tobytes()).hexdigest()
        if mode:
            assert digest==rows[-1]['sha256']
        rows.append(dict(case=case,lengths='-'.join(map(str,lengths)),mode=MODES[mode],
                         cycles=ticks,keys=keys,preload_beats=overlap,output_stalls=holds,
                         uv_hold=waits,raw_words=all_words.size,max_raw_error=raw_err,
                         max_normalized_error=norm_err,sha256=digest))
    assert next(lines,None) is None
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--real',action='store_true',help='also load local SantaCoder activation files')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd,env = build(work,args.windows_library,'tb_wide_turnover',
                        ['sram_model.sv',*PE,'cluster_fused_pe.v','wide_turnover.v','tb_wide_turnover.sv'])
        rows = check(work,cmd,env,list(jobs(args.real)))
    path = BASE/'cluster/wide_turnover.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('PASS',len(rows),'jobs, 6 aborts,',sum(r['raw_words'] for r in rows),'FP32 words, max normalized error',
          max(r['max_normalized_error'] for r in rows))
