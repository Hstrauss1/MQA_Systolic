"""Allow PE area to grow at fixed geometry, then stress the fixed-budget winner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from experiment_contention import PERIODS, run_case
from experiment_width import (Array, H, LENGTHS, NAMES, NS, OUT, ROOT, logic_energy,
                              read, replay, write)

DESIGNS = ('c1', 'c2', 'c4', 'c8', 'c16')
COLS = 256


def fixed(args):
    k, mapping, power, t, bw = args
    ii = int(mapping['interval'])
    area = float(mapping['area_um2'])*COLS*H/1e6
    rows = []
    for policy in range(3):
        sim = replay(t, COLS, int(k[1:]), ii, bw, policy)
        row = dict(tokens=t, design=k, cols=COLS, area_mm2=area, bw=bw, interval=ii,
                   **sim, time_ms=sim['cycles']*NS/1e6)
        rows.append(dict(**row, **logic_energy(row, power)))
    return rows


def variable(args):
    k, cols, ii, t, period, phase = args
    machine = Array(tokens=t, cols=cols, heads=H, macs=int(k[1:]), bandwidth=512,
                    carry_mib=8, banks=16, upper=ii)
    assert machine.ii == ii
    row = run_case(machine, period, phase)
    return dict(design=k, interval=ii, **row)


def reallocate(args):
    """Spend the area of 256 reference columns on whole columns of another PE."""
    ref, k, mapping, power, t = args
    area = {name: round(float(r['area_um2'])*1000) for name,r in mapping.items()}
    cap = COLS*area[ref]*H
    cols = cap//(area[k]*H)
    assert cols*H*area[k] <= cap < (cols+1)*H*area[k]
    ii = int(mapping[k]['interval'])
    sim = replay(t, cols, int(k[1:]), ii, 512, 0)
    row = dict(budget_design=ref, cap_mm2=cap/1e9, tokens=t, design=k, cols=cols,
               area_mm2=cols*H*area[k]/1e9, interval=ii, **sim, time_ms=sim['cycles']*NS/1e6)
    return dict(**row, **logic_energy(row, power))


def experiment(jobs):
    mapping = {r['design']: r for r in read(OUT/'mapped.csv')}
    power = {r['design']: r for r in read(ROOT/'results/power/estimates.csv')}
    columns = {r['design']: int(r['cols']) for r in read(OUT/'equal_area.csv')
               if r['cap_mm2'] == '340'}
    with ProcessPoolExecutor(jobs) as pool:
        cases = [(k, mapping[k], power[k], t, bw)
                 for t, bw, k in product(LENGTHS, (32, 128, 512), DESIGNS)]
        rows = [r for group in pool.map(fixed, cases) for r in group]
        assert len(rows) == len(cases)*3
        for t, bw, policy in product(LENGTHS, (32, 128, 512), NAMES):
            part = [r for r in rows if (r['tokens'], r['bw'], r['policy']) == (t, bw, policy)]
            # The number of bytes, updates and passes is independent of lane count.
            assert len({(r['dram_bytes'], r['updates'], r['tiles']) for r in part}) == 1
            baseline = next(r['cycles'] for r in part if r['design'] == 'c1')
            for r in part:
                r['vs_c1_same_policy'] = baseline/r['cycles']
        write(OUT/'fixed_columns.csv', rows)
        print('Fixed geometry', len(rows), 'runs', flush=True)
        baseline = {(r['tokens'],r['design']): r['cycles'] for r in rows
                    if r['bw']==512 and r['policy']=='spill'}
        cases = [(ref,k,mapping,power[k],t)
                 for ref,k,t in product(('c4','c8','c16'), DESIGNS, LENGTHS)]
        allocation = list(pool.map(reallocate, cases))
        for r in allocation:
            ref = r['budget_design']
            r['vs_fixed_columns'] = baseline[r['tokens'],ref]/r['cycles']
            if r['design']==ref:
                assert r['vs_fixed_columns']==1 and r['cols']==COLS
        write(OUT/'reallocate.csv', allocation)
        cases = [(k, columns[k], int(mapping[k]['interval']), t, period, i*period//8)
                 for t, period, i, k in product((512, 2048), PERIODS, range(8), DESIGNS)]
        rows = list(pool.map(variable, cases))
    write(OUT/'width_contention.csv', rows)
    summary = []
    for t, period, k in product((512, 2048), PERIODS, DESIGNS):
        part = [r for r in rows if (r['tokens'], r['period'], r['design']) == (t, period, k)]
        assert len({r['phase'] for r in part}) == len(part) == 8
        totals = {name: sum(r[name] for r in part) for name in (*NAMES, 'oracle', 'probe')}
        policy = min(NAMES, key=totals.get)
        assert totals['oracle'] <= totals[policy]
        summary.append(dict(tokens=t, period=period, design=k, static_policy=policy,
                            static=totals[policy], **totals))
    write(OUT/'width_contention_summary.csv', summary)
    print('Varying bandwidth', len(rows), 'runs')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs', type=int, default=4)
    experiment(cli.parse_args().jobs)
