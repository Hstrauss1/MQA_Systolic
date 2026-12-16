"""Compare extra columns with extra lanes using the exact area of 256 c8 columns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from experiment_width import H, OUT, read, write
from experiment_width_memory import run

LENGTHS = range(128, 8193, 128)
VARIANTS = ('base', 'batch16', 'external2x', 'external2x_batch16')


def main(jobs):
    baseline = {(int(r['tokens']),r['design']):int(r['cycles'])
                for r in read(OUT/'reallocate.csv') if r['budget_design']=='c8'}
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for flow, folder in [('flat',OUT), ('modular',OUT/'modular')]:
            estimates = {r['design']: r for r in read(folder/'mapped.csv')}
            area = {k: round(float(r['area_um2'])*1000) for k, r in estimates.items()}
            budget = 256*area['c8']*H
            cols = {k:budget//(H*area[k]) for k in ('c4','c8')}
            assert cols['c8']==256
            cases = [(t,k,cols[k],int(estimates[k]['interval']),variant)
                     for t,variant,k in product(LENGTHS,VARIANTS,cols)]
            values = {(r['tokens'],r['variant'],r['design']):r for r in pool.map(run,cases)}
            assert len(values)==len(cases)
            for t,variant in product(LENGTHS,VARIANTS):
                a,b = (values[t,variant,k] for k in ('c4','c8'))
                if flow=='flat' and variant=='base' and (t,'c4') in baseline:
                    assert all(r['cycles']==baseline[t,r['design']] for r in (a,b))
                for r in (a,b):
                    assert r['dram_bytes']==values[t,'base',r['design']]['dram_bytes']
                rows.append(dict(flow=flow,cap_mm2=budget/1e9,tokens=t,variant=variant,
                    c4_cols=cols['c4'],c8_cols=cols['c8'],c4_ms=a['time_ms'],c8_ms=b['time_ms'],
                    c4_bytes=a['dram_bytes'],c8_bytes=b['dram_bytes'],
                    c4_passes=a['tiles'],c8_passes=b['tiles'],
                    c4_speedup=b['cycles']/a['cycles']))
    write(OUT/'columns_vs_lanes.csv',rows)
    for flow,variant in product(('flat','modular'),VARIANTS):
        subset = [r for r in rows if r['flow']==flow and r['variant']==variant]
        print(flow,variant,subset[0]['c4_cols'],'columns, c4 faster at',
              [r['tokens'] for r in subset if r['c4_speedup']>1])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,default=4)
    main(cli.parse_args().jobs)
