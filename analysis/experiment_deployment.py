"""Fixed hardware, varying prompt length. Same predictor as experiment_adaptive."""
from dataclasses import asdict
from itertools import product

from adaptive_prefill import Machine, NAMES, SELECT, choose, simulate
from experiment_adaptive import save, OUT


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # A length appears once per profile. All other problem and hardware
    # parameters, including the host predictor, stay fixed within a profile.
    lengths = (257, 512, 769, 1024, 1537, 2048, 3073, 4096, 5121, 6144)
    for macs, bw, banks in product((2, 8, 16), (128, 512), (16, 128)):
        for t in lengths:
            m = Machine(t, 512, 32, macs, bw, 8, banks)
            i, estimates = choose(m)
            base = [simulate(m, p) for p in range(3)]
            split = simulate(m, 2, split_q=True)
            assert split['dram_bytes'] == base[2]['dram_bytes']
            assert split['sram_bytes'] <= base[2]['sram_bytes']
            costs = [r['cycles'] for r in base]
            rows.append(dict(**asdict(m), selected_id=i, selected=NAMES[i],
                             **{name+'_est':v for name,v in zip(NAMES, estimates)},
                             **{name+'_cycles':v for name,v in zip(NAMES, costs)},
                             split_cycles=split['cycles'],
                             adaptive_cycles=costs[i]+SELECT, oracle_cycles=min(costs),
                             hit=int(costs[i]==min(costs))))
        part = rows[-len(lengths):]
        totals = {x:sum(r[x+'_cycles'] for r in part)
                  for x in (*NAMES,'split','adaptive','oracle')}
        best = min(NAMES, key=totals.get)
        print(macs, bw, banks, best, round(totals[best]/totals['adaptive'],4),
              totals, ''.join(str(r['selected_id']) for r in part))
    save('deployment.csv', rows)


if __name__ == '__main__':
    main()
