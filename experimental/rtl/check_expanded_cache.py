"""Audit resident Q and U, overlapped KV loads, W4 scores and FP32 state."""
import argparse
import csv
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from check_cached import build, software, unpack
from check_wave_control import OUT
from page_vectors import simulate


ASIC=OUT.parent/'asic'
RTL='sram_model.sv fp32_math.v fp32_exp_pipe.v attention_pe.v expanded_cache.v tb_page.sv tb_expanded_probe.sv'.split()


def prepare(work,lib):
    options=work/'indicator.v'
    options.write_text('`define PAGE_TOP expanded_cache\n`define SRAM_CHECK\n')
    return build(work,lib,'tb_expanded_probe',[str(options),*RTL])


def verify(work,data,actual,counts,source,pages,stalls):
    q,k,v=data
    ref=[software(x,k,v,4)[0] for x in q]
    launches={}
    states={}
    updates=set()
    totals=None
    for line in (work/'cache.out').read_text().splitlines():
        tag,*args=line.split()
        if tag=='T':
            assert totals is None
            totals=tuple(map(int,args))
            continue
        t,page,row,key=map(int,args[:4])
        slot=(page,row if tag=='L' else row//2,key)
        if tag=='L':
            assert slot not in launches
            final=page==pages-1 and key==row*2+1
            assert int(args[4])==(2 if final else 3)
            launches[slot]=t
            continue
        tick=t-launches[slot]
        item=(row,8*page+key)
        gold=ref[row][item[1]]
        assert item[1]<=8*(pages-1)+row
        if tag=='D':
            assert tick==114 and item not in updates
            expected=gold[:3]
            words=np.concatenate([unpack(s) for s in args[4:]])
            updates.add(item)
        else:
            assert tag=='U'
            beat=int(args[4])
            assert 0<=beat<32 and beat==states.get(item,0)
            states[item]=beat+1
            expected=gold[3+4*beat:7+4*beat]
            words=unpack(args[5])
        if not np.array_equal(words.view('u4'),expected.view('u4')):
            raise AssertionError((line,words,expected))
    order=[(p,pair,j) for p in range(pages) for pair in range(4)
           for j in range(8 if p<pages-1 else 2*pair+2)]
    visits=32*(pages-1)+20
    valid=64*(pages-1)+36
    assert list(launches)==order and len(launches)==visits
    assert len(updates)==valid and updates==set(states) and set(states.values())=={32}
    if not stalls:
        assert list(launches.values())==[321+115*i for i in range(visits)]
        assert counts['cycles']==321+115*visits+66
        assert list(map(int,counts['kv_starts'].split()))==[0]+[3196+3680*i for i in range(pages-1)]
    else:
        assert min(counts[w] for w in ('kv_wait','q_wait','out_wait'))>0
    reads,writes=totals
    # All completed rows are read back once. Output stalls may repeat
    # a two-bank U read when a header has already been transferred.
    minimum=64*visits+32*valid+64*(valid-8)+64*8
    assert minimum<=reads<=minimum+2*counts['out_wait']
    assert writes==512*pages+256+64*valid
    errors=[]
    for i in range(8):
        end=8*(pages-1)+i+1
        np.testing.assert_array_equal(actual[i].view('u4'),ref[i][end-1,1:].view('u4'))
        logits=k[:end].astype('f8')@q[i].astype('f8')/np.sqrt(128.)
        weights=np.exp(logits-logits.max())
        target=(weights@v[:end].astype('f8'))/weights.sum()
        got=actual[i,2:].astype('f8')/actual[i,1]
        np.testing.assert_allclose(got,target,rtol=1e-5,atol=5e-6)
        errors.append(float(np.max(np.abs(got-target))))
    return dict(source=source,pages=pages,kv_tokens=8*pages,tokens=8,heads=1,stalls=stalls,
                **counts,expanded_cache_cycles=counts['cycles'],visits=visits,scores=valid,
                valid_updates=valid,checked_state_words=130*valid,ram_reads=reads,ram_writes=writes,
                max_abs_error=max(errors),output_sha256=hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest())


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(lib,trace_pages,extra,trace_only,keep_vcd):
    real=(OUT.parent/'activations/source/baseline.npz').is_file()
    sources=('baseline','reuse') if real else ('random',)
    prefix='expanded_cache' if real else 'expanded_cache_synthetic'
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        sim=prepare(work,lib)
        rows=[]
        def check(src,p,stall,trace=False):
            file=ASIC/f'expanded_cache_{src}.vcd' if trace and not keep_vcd else None
            data,actual,counts=simulate(work,sim,src,p,stall,file)
            row=verify(work,data,actual,counts,src,p,stall)
            print('PASS',src,p,stall,counts['cycles'],row['max_abs_error'],flush=True)
            rows.append(row)
        for src in sources:
            check(src,trace_pages,0,True)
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
        seen={}
        for r in rows:
            assert seen.setdefault(r['input_sha256'],r['output_sha256'])==r['output_sha256']
        save(OUT/(prefix+'.csv'),rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--windows-library',type=Path)
    ap.add_argument('--trace-pages',default=3,type=int)
    ap.add_argument('--extra-pages',nargs='+',default=[8,16],type=int)
    ap.add_argument('--trace-only',action='store_true')
    ap.add_argument('--keep-vcd',action='store_true',help='Leave existing input dumps untouched')
    a=ap.parse_args()
    run(a.windows_library,a.trace_pages,a.extra_pages,a.trace_only,a.keep_vcd)
