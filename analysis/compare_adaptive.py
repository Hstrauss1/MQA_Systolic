"""Re-score saved cycle counts with fixed or varying delivered bandwidth."""
import csv
from collections import defaultdict
from dataclasses import fields
from statistics import mean

from adaptive_prefill import Machine, NAMES, SELECT
from experiment_adaptive import OUT, save


def subtotal(rows, name):
    return sum(int(r[name+'_cycles']) for r in rows)


def summarize(rows):
    totals = {p:subtotal(rows, p) for p in (*NAMES, 'split', 'adaptive', 'oracle')}
    best = min(NAMES, key=totals.get)
    return dict(best_fixed=best, fixed_cycles=totals[best], **totals,
                relative=round(totals[best]/totals['adaptive'], 6))


def main():
    with (OUT/'decisions.csv').open() as f:
        test = [r for r in csv.DictReader(f) if r['suite']=='holdout']
    assert len(test) == 240
    print('holdout unique', len({tuple(r[x.name] for x in fields(Machine)) for r in test}))
    print('holdout fractional excess over oracle', subtotal(test,'adaptive')/subtotal(test,'oracle')-1)
    with (OUT/'deployment.csv').open() as f:
        rows = list(csv.DictReader(f))
    fixed, variable = defaultdict(list), defaultdict(list)
    for r in rows:
        macs, banks, bw = map(int, (r['macs'],r['banks'],r['bandwidth']))
        fixed[macs,banks,bw].append(r)
        variable[macs,banks].append(r)
    assert len(fixed)==12 and all(len(part)==10 for part in fixed.values())
    profiles = [dict(macs=m, banks=b, bw=w, **summarize(part))
                for (m,b,w),part in fixed.items()]
    save('fixed_profiles.csv', profiles)
    mixed = []
    for (m,b),part in variable.items():
        # Balanced two-regime scenario. Wrong estimates use the other
        # bandwidth for exactly the same geometry and length.
        costs = {}
        for r in part:
            costs[r['tokens'], int(r['bandwidth'])] = r
        assert len(costs)==20
        wrong = sum(int(r[costs[t,640-w]['selected']+'_cycles'])+SELECT
                    for (t,w),r in costs.items())
        dynamic = subtotal(part, 'adaptive')
        # A stronger static baseline gets a separate policy for each length,
        # selected in hindsight without seeing current bandwidth.
        by_length = sum(min(subtotal([costs[t,128],costs[t,512]],p) for p in NAMES)
                        for t,w in costs if w==128)
        mixed.append(dict(macs=m, banks=b, **summarize(part), by_length=by_length,
                          wrong=wrong, error_10pct=round(0.9*dynamic+0.1*wrong),
                          break_even_error=(by_length-dynamic)/(wrong-dynamic)
                          if wrong != dynamic else None))
    save('mixed_profiles.csv', mixed)
    for label,group in [('fixed',profiles),('mixed',mixed)]:
        print(label, 'aggregate cycles', {k:sum(r[k] for r in group) for k in
              ['fixed_cycles','adaptive','oracle']+(['by_length','wrong','error_10pct'] if label=='mixed' else [])})
        print('mean per-profile ratio',mean(r['relative'] for r in group))
    for r in mixed:
        print(r['macs'],r['banks'],r['relative'],r['break_even_error'])


if __name__ == '__main__':
    main()
