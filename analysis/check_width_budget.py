"""Cross-check the width experiment and generate a per-condition winner table."""
from collections import Counter
from itertools import product

from experiment_width import CAPS, DESIGNS, H, LENGTHS, NS, OUT, read, write


def audit(folder):
    rows = read(folder/'equal_area.csv')
    area = {r['design']:float(r['area_um2']) for r in read(folder/'mapped.csv')}
    lookup = {}
    for r in rows:
        cap, t, port, c, tiles, cycles, ii = (int(r[f]) for f in
            'cap_mm2 tokens port cols tiles cycles interval'.split())
        name = r['design']
        key = (cap,t,port,name)
        assert key not in lookup
        lookup[key]=r
        assert tiles==(t+c-1)//c
        assert c*area[name]*H <= cap*1e6 < (c+1)*area[name]*H
        packets = tiles*t-c*tiles*(tiles-1)//2
        computes = sum((t-off)*min(c,t-off) for off in range(0,t,c))*H
        assert computes==int(r['updates'])
        assert cycles >= (packets+t+tiles*(H-2))*ii
        assert float(r['time_ms'])==cycles*NS/1e6
        # Each pass reads the unfinished Q suffix. KV loaded once in total.
        assert int(r['dram_bytes'])==(packets+t)*H*256+t*512+int(r['spill_bytes'])
    assert len(lookup)==len(CAPS)*len(LENGTHS)*5*len(DESIGNS)
    winners = {}
    for cap,t,port in product(CAPS,LENGTHS,(1,2,4,8,16)):
        def cycles(k):
            return int(lookup[cap,t,port,k]['cycles'])
        k = min(DESIGNS,key=cycles)
        r = lookup[cap,t,port,k]
        assert float(r['vs_c1'])==cycles('c1')/cycles(k)
        winners[cap,t,port] = dict(cap_mm2=cap,tokens=t,pairs_per_cycle=port,
            winner=k,columns=r['cols'],passes=r['tiles'],cycles=r['cycles'],
            vs_c1=r['vs_c1'],vs_w1=r['vs_w1'])
    write(folder/'winners.csv',list(winners.values()))
    print(folder.name,Counter(r['winner'] for r in winners.values()))
    return winners


def energy_sensitivity():
    """Find when extra external traffic consumes the logic energy difference."""
    jobs = {(r['design'],int(r['tokens'])):r for r in read(OUT/'equal_area.csv')
            if int(r['cap_mm2'])==max(CAPS) and r['port']=='16'}
    totals = {(r['design'],int(r['tokens'])):r for r in read(OUT/'array_energy.csv')
              if int(r['cap_mm2'])==max(CAPS)}
    tradeoffs = []
    for t,design in product(LENGTHS,DESIGNS):
        def difference(ref):
            saved = float(totals[ref,t]['gated_mj'])-float(totals[design,t]['gated_mj'])
            bits = (int(jobs[design,t]['dram_bytes'])-int(jobs[ref,t]['dram_bytes']))*8
            return round(1e9*saved/bits,4) if saved>0 and bits>0 else None
        tradeoffs.append(dict(tokens=t,design=design,dram_bytes=jobs[design,t]['dram_bytes'],
                              logic_mj=totals[design,t]['gated_mj'],
                              vs_c1_pj_bit=difference('c1'),vs_c4_pj_bit=difference('c4')))
    write(OUT/'memory_break_even.csv',tradeoffs)


if __name__=='__main__':
    flat = audit(OUT)
    modular = audit(OUT/'modular')
    print('Same winner',sum(v['winner']==modular[k]['winner'] for k,v in flat.items()),'of',len(flat))
    energy_sensitivity()
