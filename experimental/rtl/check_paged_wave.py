"""Check every score, saved state and completed row on successive page reloads."""
import argparse
import csv
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from check_cached import software, unpack
from check_wave_control import OUT
from page_vectors import prepare, simulate

ASIC=OUT.parent/'asic'
RTL='sram_model.sv fp32_math.v fp32_exp_pipe.v systolic_scores.v interleaved_scores.v wave_banks.v lean_upper.v paged_wave.v'.split()


def exact(words,gold,msg):
    got=np.concatenate([unpack(x) for x in words])
    if not np.array_equal(got.view('u4'),np.asarray(gold).ravel().view('u4')):
        raise AssertionError((msg,got,gold))


def verify(work,data,actual,counts,source,pages,stalls,overlap=False):
    q,k,v=data
    ref=[software(x,k,v,1)[0] for x in q]
    ends=[len(k)-8+i for i in range(8)]
    starts={}
    scores=set()
    metadata=set()
    commits=set()
    for line in (work/'wave.out').read_text().splitlines():
        tag,*args=line.split()
        t,p,i,j=map(int,args[:4])
        key=p,i,j-j%2
        b=8*p+j
        if tag=='Q':
            assert j%2==0 and key not in starts
            starts[key]=t
        elif tag=='S':
            assert t==starts[key]+131+j%2 and (p,i,j) not in scores
            exact(args[4:],ref[i][b,0],line)
            scores.add((p,i,j))
        elif tag=='M':
            assert j%2 and key not in metadata and t==starts[key]+149
            exact(args[4:],ref[i][min(b,ends[i]),1:3],line)
            metadata.add(key)
        else:
            assert tag=='U' and key in metadata and j%2
            beat=int(args[4])
            assert 0<=beat<32 and (key,beat) not in commits and t==starts[key]+152+beat
            exact(args[5:],ref[i][min(b,ends[i]),3+beat*4:7+beat*4],line)
            commits.add((key,beat))
    ordered=[(p,i,j) for p in range(pages) for j in range(0,8,2)
             for i in range(j if p==pages-1 else 0,8)]
    visits=len(ordered)
    assert list(starts)==ordered and len(scores)==2*visits and len(metadata)==visits
    assert len(commits)==32*visits
    gold=np.stack([ref[i][e,1:] for i,e in enumerate(ends)])
    np.testing.assert_array_equal(actual.view('u4'),gold.view('u4'))
    errors=[]
    for i,e in enumerate(ends):
        logits=k[:e+1].astype('f8')@q[i].astype('f8')/np.sqrt(128.)
        weights=np.exp(logits-logits.max())
        target=(weights@v[:e+1].astype('f8'))/weights.sum()
        got=actual[i,2:].astype('f8')/actual[i,1]
        np.testing.assert_allclose(got,target,rtol=1e-5,atol=5e-6)
        errors.append(float(np.max(np.abs(got-target))))
    if not stalls:
        assert counts['cycles']==1408+(pages-1)*(1024 if overlap else 1432)
        starts_kv=[0]+[(p-1)*1024+697 if overlap else p*1432+32 for p in range(1,pages)]
        assert list(map(int,counts['kv_starts'].split()))==starts_kv
    else:
        assert min(counts[w] for w in ('kv_wait','q_wait','out_wait'))>0
    n=8*pages
    updates=64*(pages-1)+36
    top='paged_overlap' if overlap else 'paged_wave'
    return dict(source=source,pages=pages,kv_tokens=n,tokens=8,heads=1,stalls=stalls,
                **counts,**{top+'_cycles':counts['cycles']},visits=visits,scores=2*visits,
                valid_updates=updates,checked_state_words=visits*130,
                ram_reads=160*visits+32*updates,ram_writes=512*pages+256+64*visits,
                max_abs_error=max(errors),output_sha256=hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest())


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(lib,trace_pages,extra,trace_only,overlap=False):
    real=(OUT.parent/'activations/source/baseline.npz').is_file()
    sources=('baseline','reuse') if real else ('random',)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        top='paged_overlap' if overlap else 'paged_wave'
        sim=prepare(work,lib,top,RTL+(['paged_overlap.v'] if overlap else []))
        def check(src,p,stall,vcd=None):
            data,actual,counts=simulate(work,sim,src,p,stall,vcd)
            row=verify(work,data,actual,counts,src,p,stall,overlap)
            print('PASS',src,p,stall,counts['cycles'],row['max_abs_error'],flush=True)
            rows.append(row)
            return row
        prefix=top if real else top+'_synthetic'
        for src in sources:
            check(src,trace_pages,0,ASIC/f'{top}_{src}.vcd')
        save(ASIC/(prefix+'_reference.csv'),rows)
        if trace_only:
            return
        for p in sorted({1,2,3,4,trace_pages,*extra}):
            if p!=trace_pages:
                for src in sources:
                    check(src,p,0)
            if p<=3:
                check(sources[0],p,1)
        for src in ('random','tie','late'):
            for stall in (0,1):
                if not real and src=='random':
                    continue
                check(src,3,stall)
        by_input={}
        for r in rows:
            assert by_input.setdefault(r['input_sha256'],r['output_sha256'])==r['output_sha256']
        save(OUT/(prefix+'.csv'),rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--windows-library',type=Path)
    ap.add_argument('--trace-pages',default=3,type=int)
    ap.add_argument('--extra-pages',nargs='+',default=[],type=int)
    ap.add_argument('--trace-only',action='store_true')
    ap.add_argument('--overlap',action='store_true')
    a=ap.parse_args()
    run(a.windows_library,a.trace_pages,a.extra_pages,a.trace_only,a.overlap)
