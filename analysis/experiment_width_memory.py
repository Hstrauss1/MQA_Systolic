"""Diagnose the fixed-column saturation point with controlled memory changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from adaptive_prefill import simulate
from experiment_widen import COLS
from experiment_width import Array, H, NS, OUT, read, write

# The batch sweeps at constant query slots per direction separate batching
# from increasing the queue's payload capacity. Launch storage is separate.
CHANGES = {
    'base': {},
    'fifo8': dict(fifo=8),
    'batch8': dict(batch=8),
    'batch16': dict(batch=16),
    'batch8_fifo4': dict(batch=8, fifo=4),
    'batch16_fifo1': dict(batch=16, fifo=1),
    'bank32': dict(banks=32),
    'capacity128': dict(carry_mib=128),
    'capacity128_bank32': dict(carry_mib=128, banks=32),
    'external2x': dict(bandwidth=1024),
    'external2x_batch16': dict(bandwidth=1024, batch=16),
    'zero_row_turn': dict(open_cycles=0, turn_cycles=0),
}


def run(args):
    t, k, cols, ii, variant = args
    params = dict(tokens=t, cols=cols, heads=H, macs=int(k[1:]), upper=ii,
                  carry_mib=8, banks=16)
    m = Array(**(params | CHANGES[variant]))
    r = simulate(m, 0)
    steps = r['cycles']
    return dict(tokens=t, design=k, cols=cols, variant=variant, interval=ii,
                bandwidth=m.bandwidth, banks=m.banks, carry_mib=m.carry_mib,
                batch=m.batch, fifo=m.fifo, queued_queries=m.batch*m.fifo,
                open_cycles=m.open_cycles, turn_cycles=m.turn_cycles,
                time_ms=steps*NS/1e6, bus_utilization=r['dram_busy']/steps,
                freeze_fraction=r['freeze_cycles']/steps, **r)


def main(jobs):
    refs = {(int(r['tokens']), r['design'], int(r['cols'])): r
            for r in read(OUT/'fixed_columns.csv') if r['bw']=='512' and r['policy']=='spill'}
    refs.update({(int(r['tokens']), r['design'], int(r['cols'])): r
                 for r in read(OUT/'equal_area.csv') if r['cap_mm2']=='340' and r['port']=='16'})
    cases = [(t,k,cols,int(ref['interval']),name) for (t,k,cols),ref in refs.items()
             if k in ('c4','c8','c16') and t in (2048,8192) for name in CHANGES]
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(run, cases))
    assert len(rows)==2*2*3*len(CHANGES)
    for r in rows:
        ref = refs[r['tokens'], r['design'], r['cols']]
        assert r['tiles']==int(ref['tiles'])
        if r['variant']=='base':
            assert r['cycles']==int(ref['cycles'])
        if r['carry_mib']==8:
            assert r['dram_bytes']==int(ref['dram_bytes'])
        else:
            # At 82 columns, even 128 MiB leaves a small tail off chip.
            state = H*130*4
            slots = (r['carry_mib'] << 20)//state
            spilled = sum(max(0, r['tokens']-stop-slots)
                          for stop in range(r['cols'],r['tokens'],r['cols']))
            assert r['spill_bytes']==2*state*spilled
        r['vs_base']=int(ref['cycles'])/r['cycles']
    write(OUT/'memory_changes.csv',rows)
    for t,k in product((2048,8192),('c4','c8','c16')):
        fixed = [r for r in rows if (r['tokens'],r['design'],r['cols'])==(t,k,COLS)]
        print(t,k,'fixed columns',[(r['variant'],round(r['time_ms'],2)) for r in fixed])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,default=4)
    main(cli.parse_args().jobs)
