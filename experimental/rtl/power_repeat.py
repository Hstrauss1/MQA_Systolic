"""Repeat selected width runs with a different query and longer context."""
import argparse
import csv

from power_pe import GatePE, OUT, ROOT, estimate, exercise, read_power_lib


def repeat(names, append=False, keys=24, seed=2178):
    with (OUT/'estimates.csv').open(newline='') as f:
        baseline = {r['design']:r for r in csv.DictReader(f)}
    voltage, lib = read_power_lib()
    data = []
    for name in names:
        row = baseline[name]
        pe = GatePE(ROOT/'results/width'/f'{name}_buffered.json', lib)
        assert pe.cells == int(row['cells']) and voltage == float(row['voltage'])
        error = exercise(pe, keys, seed)
        estimate(name, data, pe, keys, voltage, float(row['period_ns']), error)
        result = data[-1]
        result['seed'] = seed
        for k in ('cycles_per_key','clock_pin_pj','leakage_pj','voltage','output_load_ff'):
            assert result[k] == float(row[k])
        result['change_percent'] = 100*(result['subtotal_pj_per_key']/float(row['subtotal_pj_per_key']) - 1)
        print(name, result['subtotal_pj_per_key'], result['change_percent'], flush=True)
    if append:
        with (OUT/'repeat.csv').open(newline='') as f:
            data = [r for r in csv.DictReader(f) if r['design'] not in names] + data
    with (OUT/'repeat.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('designs', nargs='*', default=['b4','b8','w1','c4','c8'])
    cli.add_argument('--append', action='store_true')
    args = cli.parse_args()
    repeat(args.designs, args.append)
