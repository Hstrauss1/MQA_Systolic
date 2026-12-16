"""Classify the delivered bandwidth using the first mandatory cold KV load."""
import csv
from dataclasses import fields, replace
from random import Random

from adaptive_prefill import Machine, CarryDram, NAMES, SELECT, choose, divup, plan
from experiment_adaptive import OUT, save


def threshold(m):
    # The installation supplies the two service profiles and their midpoint.
    size = min(m.cols, m.tokens)*512
    common = m.latency + divup(size, m.row_bytes)*m.open_cycles
    return common + (divup(size, 128)+divup(size, 512))//2


def run():
    with (OUT/'deployment.csv').open() as f:
        rows = list(csv.DictReader(f))
    rng = Random(8634)
    probes, commands = [], []
    for idx, r in enumerate(rows):
        m = Machine(**{x.name:int(r[x.name]) for x in fields(Machine)})
        size = min(m.cols,m.tokens)*512
        drum = CarryDram(m.bandwidth, row_bytes=m.row_bytes, open_cycles=m.open_cycles,
                         latency=m.latency, turn_cycles=m.turn_cycles)
        observed = drum.reserve(0, 0, size, False)
        cutoff = threshold(m)
        slow, fast = [choose(replace(m, bandwidth=b)) for b in (128,512)]
        sid, _ = slow if observed > cutoff else fast
        assert sid == int(r['selected_id'])
        for t in plan(m,sid):
            commands.append(dict(case=idx,selected_id=sid,**vars(t)))
        # Repeat a noisy measurement on the same underlying steady workload.
        # The extra delay is paid once by every policy, including fixed policies.
        for max_delay in (0, 512, 1024, 2048):
            trials = 1 if max_delay==0 else 64
            total = misses = delay = 0
            for _ in range(trials):
                added = rng.randint(0,max_delay)
                delay += added
                i = (slow if observed+added > cutoff else fast)[0]
                misses += (observed+added > cutoff) != (m.bandwidth==128)
                total += int(r[NAMES[i]+'_cycles']) + SELECT + added
            probes.append(dict(case=idx, tokens=m.tokens, cols=m.cols, slots=m.slots(0),
                               cached_slots=m.slots(2), macs=m.macs, banks=m.banks,
                               bw=m.bandwidth, observed=observed, threshold=cutoff,
                               **{f'{label}_{p}':value for label,candidate in
                                  [('slow',slow),('fast',fast)]
                                  for p,value in zip(NAMES,candidate[1])},
                               selected_id=sid, max_delay=max_delay, trials=trials,
                               misses=misses, delay=delay, cycles=total))
    save('probes.csv',probes)
    save('probe_commands.csv',commands)
    with (OUT/'mixed_profiles.csv').open() as f:
        fixed = sum(int(r['by_length']) for r in csv.DictReader(f))
    for d in (0,512,1024,2048):
        sub = [r for r in probes if r['max_delay']==d]
        base = fixed*sub[0]['trials']+sum(r['delay'] for r in sub)
        total = sum(r['cycles'] for r in sub)
        print(d, 'max delay, misclassified',sum(r['misses'] for r in sub),'of',
              sum(r['trials'] for r in sub),'cycle saving vs by-length %',100*(1-total/base))


if __name__ == '__main__':
    run()
