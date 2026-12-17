"""Replay three paged RTL implementations over a deterministic shared link."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np

from page_vectors import simulate
from check_cached import build,software
from check_wave_control import OUT
from check_expanded_cache import RTL as CACHE
from check_paged_wave import RTL as WAVE

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'analysis'))
DESIGNS=('expanded_cache','paged_wave','paged_overlap')
# The source or sink advances one beat only after the required number
# of eligible link clocks. A bank conflict pauses outstanding service.
# No partial beat can reserve bandwidth while the consumer is blocked.
DRIVER="""
            if((kv_ready && q_ready) || (out_valid && (kv_ready || q_ready)))
                $fatal(1,"multiple owners of a single link");
            kv_valid=0; q_valid=0; out_ready=0;
            if(kv_ready || q_ready || out_valid) begin
                if(pending==0) begin
                    pending=(q_ready || out_meta) ? small_cost : big_cost;
                    owner={kv_ready,q_ready,out_valid};
                end else if(owner!={kv_ready,q_ready,out_valid}) $fatal(1,"beat preempted");
                pending=pending-1;
                if(pending==0) begin
                    kv_valid=kv_ready;
                    q_valid=q_ready;
                    out_ready=out_valid;
                end
            end
"""


def prepare(work,lib,design):
    # Preserve original protocol checks, stimulus and clock.
    # Only the transfer grants in a private bench are specialized.
    text=(HERE/'tb_page.sv').read_text()
    left=text.index('            rng=rng^')
    right=text.index('            if(kv_valid) begin k_in=',left)
    text=text[:left]+DRIVER+text[right:]
    insert=text.index('    initial begin')
    text=text[:insert]+"""
    integer pending=0,small_cost,big_cost;
    reg [2:0] owner;
    initial begin
        if(!$value$plusargs("small_cost=%d",small_cost) ||
           !$value$plusargs("big_cost=%d",big_cost)) $fatal(1,"missing transfer costs");
    end
"""+text[insert:]
    bench=work/'tb_link.sv'
    bench.write_text(chr(96)+'define PAGE_TOP '+design+'\n'+text)
    inputs=CACHE[:-2] if design=='expanded_cache' else WAVE+(['paged_overlap.v'] if design=='paged_overlap' else [])
    return build(work,lib,'tb_page',[*inputs,str(bench)])


def run(design,lib,source,pages,buses):
    entries=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        command,env=prepare(work,lib,design)
        for bus in buses:
            large=(16+bus-1)//bus
            small=(8+bus-1)//bus
            sim=([*command,f'+small_cost={small}',f'+big_cost={large}'],env)
            (q,k,v),actual,counts=simulate(work,sim,source,pages,int(large>1))
            width=4 if design=='expanded_cache' else 1
            expected=np.stack([software(x,k,v,width)[0][len(k)-8+i,1:] for i,x in enumerate(q)])
            np.testing.assert_array_equal(actual.view('u4'),expected.view('u4'))
            assert counts['kv_wait']==256*pages*(large-1)
            assert counts['q_wait']==256*(small-1)
            assert counts['out_wait']==256*(large-1)+8*(small-1)
            assert counts['cycles']>=256*(pages+1)*large+264*small
            digest=hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest()
            row=dict(design=design,source=source,pages=pages,b_per_6ns=bus,
                     kv_word_cycles=large,q_word_cycles=small,**counts,output_sha256=digest)
            print('PASS',design,bus,row['cycles'],row['kv_starts'],flush=True)
            entries.append(row)
    return entries


def main(lib,source,pages,buses,jobs):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        fs=[pool.submit(run,d,lib,source,pages,buses) for d in DESIGNS]
        rows=[r for f in fs for r in f.result()]
    assert len({r['input_sha256'] for r in rows})==1
    for d in DESIGNS:
        assert len({r['output_sha256'] for r in rows if r['design']==d})==1
    path=OUT/('page_link.csv' if source=='reuse' and pages==3 else f'page_link_{source}_{pages}.csv')
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    from page_link import check
    check(path)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--windows-library',type=Path)
    p.add_argument('--source',choices=['reuse','baseline','random'],default='reuse')
    p.add_argument('--pages',type=int,default=3)
    p.add_argument('--jobs',type=int,default=2)
    args=p.parse_args()
    main(args.windows_library,args.source,args.pages,(16,8,4,2,1),args.jobs)
