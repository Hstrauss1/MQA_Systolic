"""Conditional direct-clock costs for one mapped DFF_X1 using Nangate45."""

from itertools import product

from power_internal import DEST, register_events, write_csv
from power_internal_lib import read_arcs
from power_pe import read_power_lib


def costs():
    kind = 'DFF_X1'
    arcs = read_arcs({kind})[kind]
    voltage, lib = read_power_lib()
    load = lib[kind][1]['CK']
    pin_fj = load * voltage**2
    rows = []
    for old_q, d, next_d in product((0,1), repeat=3):
        hidden = [float(arcs[k].tables[e].at(0.030,0.)[0])
                  for pin,k,e in register_events(arcs,old_q,d,next_d,True) if pin=='CK']
        assert len(hidden)==2
        rows.append(dict(old_q=old_q,d=d,next_d=next_d,held=int(d==old_q),
                         stationary=int(d==old_q==next_d),pin_ff=load,ck_pin_fj=pin_fj,
                         ck_rise_fj=hidden[0],ck_fall_fj=hidden[1],ck_total_fj=pin_fj+sum(hidden)))
    return rows


if __name__=='__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    data = costs()
    write_csv(DEST/'clock.csv',data)
    for group in ('all','held','stationary'):
        values=[r['ck_total_fj'] for r in data if group=='all' or r[group]]
        print(group, min(values), max(values),'fJ')
