"""Evaluate a frozen, geometry-only schedule choice against three event replays."""
import csv
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean
from random import Random

from adaptive_prefill import Machine, NAMES, SELECT, choose, estimate, simulate, plan

OUT = Path(__file__).resolve().parents[1]/'results'/'adaptive'


def cases():
    for macs in (1, 2, 4, 8, 16):
        yield 'anchor', Machine(macs=macs)
    # Development grid used to diagnose the first estimator's row cost.
    shapes = [(1025, 128, 8, 1), (2053, 256, 16, 4), (3073, 512, 32, 8),
              (4099, 1024, 48, 16), (6145, 1024, 64, 32), (8193, 2048, 64, 64)]
    for (t, c, h, s), macs, bw, banks in product(
            shapes, (1, 4, 8, 16), (128, 256, 512), (16, 64, 128)):
        yield 'development', Machine(t, c, h, macs, bw, s, banks)
    # Change one interface parameter at a time at the reference geometry.
    for macs in (4, 16):
        m = Machine(macs=macs)
        for field, values in dict(banks=[8, 16, 32, 128], row_bytes=[8192, 32768],
                                  fifo=[1, 4], batch=[1, 8], latency=[120],
                                  upper=[14, 28], carry_mib=[8, 128, 256],
                                  turn_cycles=[32], launch=[256]).items():
            for value in values:
                yield field, replace(m, **{field:value})
    # Fresh holdout after adding the fragmented-stream correction.
    rng = Random(20261215)
    pick = rng.choice
    for t, c, h, s in [(769,128,8,1), (1537,256,16,3), (2500,512,24,6),
                        (3987,512,32,12), (5201,1024,48,24), (7169,1024,64,48)]:
        for _ in range(40):
            yield 'holdout', Machine(t, c, h, pick([1,2,4,8,16]), pick([128,256,512]),
                                     pick([s,2*s]), pick([16,32,64,128]),
                                     row_bytes=pick([8192,32768,65536]),
                                     latency=pick([40,80,120]), batch=pick([2,4,8]),
                                     fifo=pick([1,2,4]), upper=pick([7,14]))


def save(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def report(rows):
    costs = {p:sum(r[p+'_cycles'] for r in rows) for p in NAMES}
    total = sum(r['adaptive_cycles'] for r in rows)
    losses = sorted(r['regret_pct'] for r in rows)
    print('cases', len(rows), 'correct incl ties', sum(r['hit'] for r in rows))
    print('selected', Counter(r['selected'] for r in rows))
    print('fastest, lower ID on ties', Counter(r['fastest'] for r in rows))
    print('totals', costs, 'adaptive', total, 'oracle', sum(r['oracle_cycles'] for r in rows))
    print('mean, p95, worst %', mean(losses), losses[ceil(len(rows)*.95)-1], losses[-1])
    print('aggregate speedup vs fastest fixed', min(costs.values())/total)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    decisions, counters, commands = [], [], []
    for idx, (suite, m) in enumerate(cases()):
        selected, predictions = choose(m)
        old = min(range(3), key=lambda i: estimate(m, i, fragmented=False))
        # Emit the requested host command stream before running any contender.
        for t in plan(m, selected):
            commands.append(dict(case=idx, selected_id=selected, **asdict(t)))
        results = []
        for i, name in enumerate(NAMES):
            trace = [] if suite == 'anchor' and m.macs == 16 else None
            result = simulate(m, i, trace)
            counters.append(dict(case=idx, policy=name, **result))
            results.append(result['cycles'])
            if trace is not None:
                with (OUT/(name+'_trace.csv')).open('w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['requested','completed','stream','offset','bytes','write'])
                    w.writerows(trace)
        fastest = min(range(3), key=results.__getitem__)
        oracle = results[fastest]
        cost = results[selected]+SELECT
        decisions.append(dict(
            case=idx, suite=suite, **asdict(m),
            **{n+'_est':v for n,v in zip(NAMES,predictions)},
            **{n+'_cycles':v for n,v in zip(NAMES,results)},
            selected_id=selected, selected=NAMES[selected], fastest=NAMES[fastest],
            original_id=old, original_cycles=results[old]+SELECT,
            hit=int(results[selected] == oracle), oracle_cycles=oracle,
            adaptive_cycles=cost, regret_pct=round(100*(cost/oracle-1), 6)))
    save('decisions.csv', decisions)
    save('counters.csv', counters)
    save('commands.csv', commands)
    print(len(decisions), 'decisions,', len(counters), 'runs,', len(commands), 'commands')
    for suite in ('development', 'holdout'):
        print(suite)
        report([r for r in decisions if r['suite']==suite])


if __name__ == '__main__':
    main()
