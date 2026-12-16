"""Time causal attention on layer-zero SantaCoder activations from real Python sources."""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/activations'
SRC=OUT/'source'
COMMIT='ddf5b185ef0e8e0470d1f9758e6e696cce0ac84d'
PROMPTS={'baseline':'analysis/baseline_mqa_model.py','reuse':'analysis/kv_reuse_model.py'}
SCALE=np.float32(128**-0.5)


def save(stem,rows):
    with (OUT/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def activations():
    from tokenizers import Tokenizer
    cfg=json.loads((SRC/'config.json').read_bytes())
    tok=Tokenizer.from_file(str(SRC/'tokenizer.json'))
    header=json.loads((SRC/'header.bin').read_bytes()[8:])
    assert cfg['multi_query'] and cfg['n_embd']==2048 and cfg['n_head']==16
    assert cfg['scale_attn_weights'] and cfg['n_positions']==2048
    manifest=json.loads((OUT/'inputs.json').read_bytes())
    for name,digest in manifest['sha256'].items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest, name

    def tensor(key):
        key='transformer.'+key
        return np.memmap(SRC/(key+'.f16'),mode='r',dtype='<f2',shape=tuple(header[key]['shape']))

    meta=[]
    for label,path in PROMPTS.items():
        body=subprocess.check_output(['git','show',COMMIT+':'+path],cwd=ROOT)
        tokens=tok.encode(body.decode('utf8'),add_special_tokens=False).ids
        print(path,len(tokens),'tokens',flush=True)
        assert len(tokens)>=2048
        ids=np.array(tokens[:2048],dtype='<i4')
        x=tensor('wte.weight')[ids].astype('f4')+tensor('wpe.weight')[:2048].astype('f4')
        x-=x.mean(axis=1,keepdims=True)
        x/=np.sqrt((x*x).mean(axis=1,keepdims=True)+np.float32(cfg['layer_norm_epsilon']))
        x*=tensor('h.0.ln_1.weight').astype('f4')
        x+=tensor('h.0.ln_1.bias').astype('f4')
        proj=x@tensor('h.0.attn.c_attn.weight').astype('f4').T
        proj+=tensor('h.0.attn.c_attn.bias').astype('f4')
        q,k,v=np.split(proj.astype('<f2'),[2048,2176],axis=-1)
        q=q.reshape(2048,16,128).transpose(1,0,2).copy()
        assert all(np.isfinite(a).all() for a in (q,k,v))
        np.savez(SRC/(label+'.npz'),q=q,k=k,v=v)
        digest=lambda b:hashlib.sha256(b).hexdigest()
        meta.append(dict(label=label,commit=COMMIT,path=path,source_hash=digest(body),
                         total_tokens=len(tokens),token_hash=digest(ids.tobytes()),
                         activation_hash=digest(q.tobytes()+k.tobytes()+v.tobytes())))
    save('prompts',meta)


def load(label,n):
    with np.load(SRC/(label+'.npz')) as z:
        return [z[key][..., :n,:].astype('f4',order='C') for key in ('q','k','v')]


def dense(q,k,v):
    # One materialized square score matrix per head, overwritten by probabilities.
    out=np.empty_like(q)
    mask=np.triu(np.ones((len(k),len(k)),dtype=bool),1)
    for h,head in enumerate(q):
        a=head@k.T
        a*=SCALE
        a[mask]=-np.inf
        a-=a.max(axis=-1,keepdims=True)
        np.exp(a,out=a)
        a/=a.sum(axis=-1,keepdims=True)
        out[h]=a@v
    return out


def tiled(q,k,v,kv_outer=False,tile=128):
    # Identical live query/key tile pairs, math and precision in either loop order.
    # Batch heads together. Only KV-outer retains all query states between passes.
    heads,n,d=q.shape
    out=np.empty_like(q)
    mask=np.triu(np.ones((tile,tile),dtype=bool),1)
    depth=n if kv_outer else min(n,tile)
    sums=np.zeros((heads,depth,1),dtype='f4')
    maxima=np.full_like(sums,-np.inf)
    numer=np.zeros((heads,depth,d),dtype='f4')
    for a in range(0,n,tile):
        if not kv_outer:
            sums.fill(0)
            maxima.fill(-np.inf)
            numer.fill(0)
        for b in (range(a,n,tile) if kv_outer else range(0,a+1,tile)):
            i,j=(b,a) if kv_outer else (a,b)
            lo=i if kv_outer else 0
            r=slice(lo,lo+min(tile,n-i))
            old=maxima[:,r]
            s=q[:,i:i+tile]@k[j:j+tile].T
            s*=SCALE
            if i==j:
                s[:,mask[:s.shape[1],:s.shape[2]]]=-np.inf
            m=np.maximum(old,s.max(axis=-1,keepdims=True))
            scale=np.exp(old-m)
            s-=m
            np.exp(s,out=s)
            sums[:,r]*=scale
            sums[:,r]+=s.sum(axis=-1,keepdims=True)
            numer[:,r]*=scale
            numer[:,r]+=s@v[j:j+tile]
            maxima[:,r]=m
        if not kv_outer:
            z=min(tile,n-a)
            np.divide(numer[:,:z],sums[:,:z],out=out[:,a:a+z])
    if kv_outer:
        np.divide(numer,sums,out=out)
    return out


def reference(q,k,v):
    scores=q.astype('f8')@k.astype('f8').T/np.sqrt(128.)
    w=np.exp(scores-scores.max(axis=-1,keepdims=True))
    return (w/w.sum(axis=-1,keepdims=True))@v.astype('f8')


def timings(repeat):
    import tokenizers
    host=dict(python=platform.python_version(),cpu=platform.machine(),system=platform.system(),
              numpy=np.__version__,tokenizers=tokenizers.__version__,threads_requested=1,
              tile=128,repeat=repeat,warmup=1,seed=8947)
    try:
        import threadpoolctl
        host['blas']=[{k:info[k] for k in ('internal_api','version','num_threads')}
                      for info in threadpoolctl.threadpool_info()]
    except ImportError:
        pass
    (OUT/'host.json').write_text(json.dumps(host,indent=2))
    methods={'dense':dense,'q_tiled':tiled,'kv_pass':lambda *x:tiled(*x,kv_outer=True)}
    rng=random.Random(8947)
    runs=[]
    rows=[]
    for label in PROMPTS:
        for n in (128,512,1024,2048):
            x=load(label,n)
            q,k,v=x
            ix=np.unique(np.linspace(0,n-1,17,dtype=int))
            ref=np.stack([reference(q[:,i],k[:i+1],v[:i+1]) for i in ix],axis=1)
            warm={m:f(*x) for m,f in methods.items()}
            np.testing.assert_array_equal(warm['q_tiled'],warm['kv_pass'])
            err={m:float(np.abs(y[:,ix]-ref).max()) for m,y in warm.items()}
            for y in warm.values():
                np.testing.assert_allclose(y[:,ix],ref,rtol=1e-5,atol=5e-6)
                np.testing.assert_allclose(y,warm['dense'],rtol=1e-5,atol=5e-6)
            del warm
            times={m:[] for m in methods}
            for iteration in range(repeat):
                order=list(methods)
                rng.shuffle(order)
                for m in order:
                    start=perf_counter_ns()
                    out=methods[m](*x)
                    ms=(perf_counter_ns()-start)/1e6
                    del out
                    times[m].append(ms)
                    runs.append(dict(label=label,tokens=n,method=m,iteration=iteration,ms=ms))
            med={m:statistics.median(t) for m,t in times.items()}
            print(label,n,med,err,flush=True)
            for m,t in times.items():
                rows.append(dict(label=label,tokens=n,method=m,median_ms=med[m],min_ms=min(t),
                                 max_ms=max(t),max_abs_vs_fp64=err[m],
                                 method_ms_over_kv_ms=med[m]/med['kv_pass']))
            save('cpu_runs',runs)
            save('cpu',rows)


def rtl(lib):
    sys.path.insert(0,str(ROOT/'experimental/rtl'))
    from block_custom import replay
    rows=[]
    for n in (512,2048):
        for label in PROMPTS:
            q,k,v=load(label,n)
            # Select the most diffuse final-row head, ties by lowest head index.
            a=q[:,-1].astype('f8')@k.astype('f8').T/np.sqrt(128.)
            w=np.exp(a-a.max(axis=-1,keepdims=True))
            h=int(np.argmax(w.sum(axis=1)))
            vec=q[h,-1]
            ref=reference(vec,k,v)
            for lanes in (4,8):
                for serial in (True,False):
                    result=replay(vec,k,v,lanes,lib=lib,serial=serial)
                    diff=np.abs(result['normalized']-ref)
                    row=dict(label=label,tokens=n,head=h,lanes=lanes,serial=int(serial),
                             cycles=result['cycles'],max_abs=diff.max(),rms=np.sqrt((diff**2).mean()),
                             failures=int((diff>5e-6+1e-5*np.abs(ref)).sum()))
                    rows.append(row)
                    print(row,flush=True)
                    save('rtl',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','time','rtl'])
    p.add_argument('--repeat',type=int,default=7)
    p.add_argument('--iverilog',type=Path)
    args=p.parse_args()
    if args.action=='prepare':
        activations()
    elif args.action=='time':
        timings(args.repeat)
    else:
        rtl(args.iverilog)
