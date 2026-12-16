"""Break-even sensitivity for the unbuilt high-fanout KV broadcast path."""
from real_attention import DEST, DIGEST, DESIGNS, NS, read, write


def margins(prefix):
    data = read(DEST/(prefix+'per_length_512_0.csv'))
    for tag in DIGEST:
        def total(w,field):
            return sum(int(r[tag])*int(r[field]) for r in data if int(r['lanes'])==w)
        fastest = min(DESIGNS,key=lambda w:total(w,'linked_cycles'))
        for w in DESIGNS:
            base = total(w,'cached_cycles')
            broadcasts = total(w,'cached_key_steps')
            for other in sorted({w,fastest}):
                target = total(other,'linked_cycles')
                # Exposed extra clocks per key, at unchanged clock and area.
                gap = (target-base)/broadcasts
                assert abs(base+gap*broadcasts-target)<1e-3
                yield dict(storage='sram' if prefix else 'registers',trace=tag,
                           cached_lanes=w,linked_lanes=other,linked_cycles=target,
                           cached_cycles=base,broadcast_steps=broadcasts,
                           extra_cycles_per_step=gap,break_even_period_ns=NS*target/base)


if __name__=='__main__':
    rows = list(margins(''))
    if (DEST/'sram_per_length_512_0.csv').exists():
        rows.extend(margins('sram_'))
    write(DEST/'margins.csv',rows)
    for r in rows:
        print(r['storage'],r['trace'],r['cached_lanes'],r['linked_lanes'],
              round(r['extra_cycles_per_step'],2),round(r['break_even_period_ns'],3))
