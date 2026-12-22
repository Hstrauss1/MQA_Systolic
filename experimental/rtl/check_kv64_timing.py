"""Collect every pass boundary in the fixed-length KV64 test. No RTL edits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

from check_kv64 import D, compile_sim, run_case, save


def measure(lib, p):
    h, c, l, u = 4, 32//p, 4, 7
    shape = h, c, p, l, u
    rows, transitions = [], []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sim = compile_sim(work, lib, *shape)
        for mode in ('decode','causal','dense'):
            batch, ev = run_case(work, sim, causal=mode!='dense', decode=mode=='decode',
                                 detail=False, shape=shape)
            run, = batch
            spans = []
            for b in range(0,c*p,c):
                first_load = ev['K'][b,0]
                launches = [tick for (base,i),tick in ev['Q'].items() if base==b]
                first, last = min(launches), max(launches)
                first_upper = min(v for (r,i,k),v in ev['I'].items() if k==b)
                last_upper = max(v for (r,i,k),v in ev['E'].items() if k==b)
                gap = (D+l-1)//l
                span = last_upper+1-first_load
                assert span == D+(len(launches)-1)*gap+D+h+c*u
                spans.append(span)
                if b:
                    transitions.append(dict(mode=mode,passes=p,cols=c,next_base=b,
                        prior_last_q=prev_q,prior_last_tail=prev_tail,
                        new_load=first_load,new_first_q=first,new_first_upper=first_upper,
                        tail_to_q_idle=first-prev_tail-1,tail_to_upper_idle=first_upper-prev_tail-1,
                        launch_excess=first-prev_q-gap,
                        exposed_restore=first_upper-(first+D)))
                prev_tail,prev_q = last_upper,last
            assert sum(spans)==run['cycles']
            rows.append(dict(mode=mode,heads=h,cols=c,passes=p,cycles=run['cycles'],
                             per_pass='|'.join(map(str,spans)),kv_pairs=run['kv_vectors'],
                             queries=run['queries'],restores=run['restores'],
                             output_sha256=run['output_sha256']))
            print('PASS',mode,p,spans,flush=True)
    return rows,transitions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--windows-library', type=Path)
    parser.add_argument('--original-only', action='store_true')
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = list(pool.map(lambda p: measure(args.windows_library,p),
                                [2] if args.original_only else [1,2,4]))
    rows = [r for batch,_ in batches for r in batch]
    boundaries = [r for _,events in batches for r in events]
    if args.original_only:
        print(*boundaries,sep='\n')
        save('original_timing.csv',rows)
        save('original_boundaries.csv',boundaries)
        return
    for mode in ('decode','causal','dense'):
        comparable = [r for r in rows if r['mode']==mode]
        assert len({r['output_sha256'] for r in comparable})==1
        for r in comparable:
            r['cycles_over_one_pass']=r['cycles']/comparable[0]['cycles']
    save('timing.csv',rows)
    save('boundaries.csv',boundaries)


if __name__ == '__main__':
    main()
