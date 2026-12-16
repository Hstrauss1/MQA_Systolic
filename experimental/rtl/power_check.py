"""Audit saved activity traces independently, write common-period sensitivity."""
import csv
import gzip
import math
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / 'results/power'


def check(row, common_ns):
    name = row['design']
    keys = int(row['keys'])
    cycles = int(row['cycles_per_key'])
    qw, vw = int(row['qk_width']), int(row['uv_width'])
    vector_cycles = 2*(128//vw)+1 if name.startswith('c') else 3*(128//vw)
    assert cycles == 128//qw + qw-1 + vector_cycles + (10 if name=='direct' else 15)
    supply = float(row['voltage'])
    load = float(row['output_load_ff'])
    totals = Counter()
    seen = set()
    with gzip.open(OUT / f'{name}_activity.csv.gz', 'rt', newline='') as inp:
        for net in csv.DictReader(inp):
            bit = int(net['bit'])
            assert bit not in seen
            seen.add(bit)
            changes = int(net['toggles'])
            rises = int(net['rises'])
            source = net['source']
            pins = int(net['output_pins'])
            ff = float(net['pin_ff'])
            assert min(changes, rises, pins, ff) >= 0
            assert abs(changes - 2*rises) <= 1
            if source == 'clock':
                assert rises == cycles*keys and ff == float(row['clock_pin_ff'])
                totals['clocks'] += 1
            else:
                assert changes <= cycles*keys
                totals['nonclock_toggles'] += changes
                totals['nonclock_rises'] += rises
            field = dict(clock='clock_pin_pj', cell='net_pj', input='input_pj')[source]
            totals[field] += rises * ff * supply**2 * 0.001 / keys
            totals['output_pj'] += pins * rises * load * supply**2 * 0.001 / keys
            totals['outputs'] += pins
    assert totals.pop('clocks') == 1
    assert totals.pop('outputs') == 101 + 32*vw
    power = float(row['leakage_uw'])
    period = float(row['period_ns'])
    assert common_ns >= period
    switching = sum(v for k, v in totals.items() if k.endswith('_pj'))
    totals['leakage_pj'] = power * cycles * period / 1000
    totals['subtotal_pj_per_key'] = switching + totals['leakage_pj']
    for field, value in totals.items():
        assert math.isclose(float(row[field]), value, rel_tol=1e-10), (name, field, value, row[field])
    subtotal = totals['subtotal_pj_per_key']
    # Traffic-only sensitivity, separate from the mapped logic model.
    state = (128+2)*4
    transfer = 3*128*2 + 2*state
    return dict(design=name, switching_pj_per_key=switching,
                common_period_ns=common_ns, common_subtotal_pj_per_key=switching+power*cycles*common_ns/1000,
                state_read_write_bytes=2*state, qkv_and_state_bytes=transfer,
                state_break_even_pj_bit=subtotal/(16*state), all_break_even_pj_bit=subtotal/(8*transfer))


if __name__ == '__main__':
    with (OUT/'estimates.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows and len({r['design'] for r in rows}) == len(rows)
    common = math.ceil(max(float(r['period_ns']) for r in rows))
    results = [check(row, common) for row in rows]
    with (OUT/'sensitivity.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(f'PASS: verified {len(results)} designs at individual periods, sensitivity at {common} ns')
