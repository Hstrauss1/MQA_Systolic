"""Controlled periodic contention on one synthetic link. See experimental/contention.md."""
import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

from adaptive_prefill import Machine, NAMES, SELECT, choose, simulate
from experiment_probe import threshold
from variable_dram import VariableDram

OUT = Path(__file__).resolve().parents[1] / 'results' / 'contention'
PERIODS = (1024, 65536, 1048576, 16777216)
HARDWARE = ((2, 16), (8, 16), (8, 128), (16, 128))
LENGTHS = (1025, 2048, 3073)
HISTORY = 4096
CONTROLS = ('probe', 'recent', 'mean')


class JobChannel(VariableDram):
    """Optionally pause the caller after the common first mandatory KV load."""
    def __init__(self, machine, period, phase, select=0):
        super().__init__(period, phase, row_bytes=machine.row_bytes,
                         open_cycles=machine.open_cycles, turn_cycles=machine.turn_cycles,
                         latency=machine.latency)
        self.select = select
        self.observed = None

    def reserve(self, earliest, offset, size, write):
        end = super().reserve(earliest, offset, size, write)
        if self.observed is None:
            assert offset == 0 and size > 0 and not write
            self.observed = end - earliest
            return end + self.select
        return end


@lru_cache(maxsize=None)
def select(machine, bw):
    return choose(replace(machine, bandwidth=bw))[0]


def run_case(m, period, phase):
    # Evaluate only the common cold KV transfer. The full replay below includes
    # this mandatory load once at the same timestamp. No second transfer is paid.
    channel = JobChannel(m, period, phase)
    channel.reserve(m.launch, 0, min(m.tokens, m.cols)*512, False)
    observed = channel.observed
    # Recent history is an optimistic utilization counter: previous available
    # raw byte slots, including idle cycles. No future phases are used.
    recent = channel.capacity(-HISTORY, 0) // HISTORY
    predictions = dict(probe=128 if observed > threshold(m) else 512, recent=recent, mean=320)
    choices = {label:select(m, bw) for label,bw in predictions.items()}
    row = dict(tokens=m.tokens, macs=m.macs, banks=m.banks, cols=m.cols, heads=m.heads,
               carry_mib=m.carry_mib, period=period, phase=phase, phase_sixteenth=16*phase//period,
               observed=observed, threshold=threshold(m))

    def replay(p, cost=0, split=False):
        bus = JobChannel(m, period, phase, cost)
        result = simulate(m, p, split_q=split, dram=bus)
        assert bus.observed == observed
        assert bus.busy_cycles == bus.data_cycles + bus.turns*m.turn_cycles + bus.row_misses*m.open_cycles
        assert result['dram_bytes'] <= bus.data_capacity <= bus.capacity(0, result['cycles'])
        return result['cycles']

    for p,name in enumerate(NAMES):
        row[name] = replay(p)
    row['split'] = replay(2, split=True)
    row['oracle'] = min(row[name] for name in NAMES)
    delayed = {p:replay(p, SELECT) for p in set(choices.values())}
    for label,p in choices.items():
        row[label+'_bw'] = predictions[label]
        row[label+'_policy'] = NAMES[p]
        row[label] = delayed[p]
        row[label+'_hit'] = int(row[NAMES[p]] == row['oracle'])
    # Diagnostic only. The actual controller never sees future phase changes.
    half = period // 2
    row['probe_changes'] = (phase+row['probe']-1)//half - phase//half
    return row


def summarize(rows, label, value):
    # A static controller has one decision for each hardware profile and
    # length. A stricter baseline can also know the period, but never phase.
    groups = defaultdict(list)
    for r in rows:
        groups[r['macs'], r['banks'], r['tokens'], r['period']].append(r)
    static = static_split = 0
    for part in groups.values():
        assert len(part) == 8
        best = min(sum(r[p] for r in part) for p in NAMES)
        static += best
        static_split += min(best, sum(r['split'] for r in part))
    total = dict(scope=label, value=value, cases=len(rows), static=static,
                 static_with_split=static_split, oracle=sum(r['oracle'] for r in rows))
    for c in CONTROLS:
        cycles = sum(r[c] for r in rows)
        total[c] = cycles
        total[c+'_hits'] = sum(r[c+'_hit'] for r in rows)
        total[c+'_saving_pct'] = round(100*(1-cycles/static), 5)
    return total


def save(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(shift=False):
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = 'shifted_' if shift else ''
    rows = []
    for (macs,banks),t,period,eighth in product(HARDWARE, LENGTHS, PERIODS, range(8)):
        m = Machine(tokens=t, cols=512, heads=32, macs=macs, carry_mib=8, banks=banks)
        rows.append(run_case(m, period, (2*eighth+int(shift))*period//16))
    save(prefix+'jobs.csv', rows)
    summary = [summarize(rows, 'overall', 'all')]
    for period in PERIODS:
        summary.append(summarize([r for r in rows if r['period']==period], 'period', period))
    for macs,banks in HARDWARE:
        summary.append(summarize([r for r in rows if (r['macs'],r['banks']) == (macs,banks)],
                                 'macs_banks', f'{macs}_{banks}'))
    save(prefix+'summary.csv', summary)
    for row in summary:
        print(row['scope'], row['value'], 'static', row['static'], 'cycle savings %',
              {c:row[c+'_saving_pct'] for c in CONTROLS})
    # Also compare an offline winner per hardware profile, and per length
    # within a profile. Neither of these two policies knows period or phase.
    static = []
    for by_length in (False, True):
        groups = defaultdict(list)
        for row in rows:
            groups[row['macs'],row['banks'],row['tokens'] if by_length else 'all'].append(row)
        for (macs,banks,t),part in groups.items():
            costs = {p:sum(r[p] for r in part) for p in (*NAMES,'split')}
            name = min(NAMES, key=costs.get)
            static.append(dict(macs=macs, banks=banks, tokens=t, cases=len(part),
                               best=name, cycles=costs[name], **costs,
                               **{c:sum(r[c] for r in part) for c in CONTROLS}))
    save(prefix+'static.csv', static)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shift', action='store_true', help='offset all start phases by 1/16 period')
    main(parser.parse_args().shift)
