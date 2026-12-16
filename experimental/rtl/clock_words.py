"""First-order clock savings for the linked PE word enables at 5 ns."""
import csv

from liberty_paths import attr, groups
from map_linked import LIB, OUT
from power_internal_lib import read_arcs, select


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def table(out,rows):
    with (OUT/out).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def gate_cost(kind,body,arcs,load):
    pins=dict(groups(body,'pin'))
    assert load<=float(attr(pins['GCK'],'max_capacitance'))
    # Enable transitions during the low phase. Assume E holds through both
    # clock edges and count CK hidden and GCK output charging separately.
    def cycle(pin,related,enabled):
        i=select(arcs,pin,related,dict(CK=0,GCK=0,E=enabled))
        cost=0.
        for edge in arcs[i].tables:
            value,cx,cy=edge.at(.030,load)
            assert not cx and not cy
            cost+=float(value)
        return cost
    ck=float(attr(pins['CK'],'capacitance'))*1.1**2
    enable=float(attr(pins['E'],'capacitance'))*1.1**2
    disabled=ck+cycle('CK',None,0)
    enabled=ck+cycle('CK',None,1)+cycle('GCK','CK',1)+enable+cycle('E',None,0)
    # GCK driving the active DFF pins is retained in the original baseline.
    return dict(cell=kind,load_ff=load,area_um2=float(attr(body,'area')),
                leak_fj_cycle=float(attr(body,'cell_leakage_power'))*.005,
                disabled_fj=disabled,enabled_fj=enabled)


def main():
    power=OUT.parent/'power'/'internal'
    gates={'CLKGATE_X2','CLKGATE_X4','CLKGATE_X8'}
    arcs=read_arcs(gates)
    lib=dict(groups(LIB.read_text(encoding='utf8'),'cell'))
    rows=read(power/'clock.csv')
    hold=[float(r['ck_total_fj']) for r in rows if r['stationary']=='1']
    assert len(hold)==2
    ff=float(rows[0]['pin_ff'])
    per_word=[]
    for width,q_gate,u_gate in ((4,'CLKGATE_X2','CLKGATE_X4'),(8,'CLKGATE_X4','CLKGATE_X8')):
        for role,gate,bits in [('q',q_gate,16*width),('u',u_gate,32*width)]:
            cost=gate_cost(gate,lib[gate],arcs[gate],bits*ff)
            per_word.append(dict(lanes=width,word=role,bits=bits,words=128//width,**cost))
    table('word_gates.csv',per_word)
    def savings(w,ticks,slots):
        group=[x for x in per_word if x['lanes']==w]
        assert sum(g['bits']*g['words'] for g in group)==6144
        overhead=sum(g['words']*(slots*g['enabled_fj']+(ticks-slots)*g['disabled_fj']+
                                 ticks*g['leak_fj_cycle']) for g in group)
        area=sum(g['words']*g['area_um2'] for g in group)
        avoided=6144*(ticks-slots)*sum(hold)/len(hold)
        assert 0<overhead<avoided
        return dict(area_added_um2=area,gates=sum(g['words'] for g in group),
                    gross_pj=avoided/1000,gate_pj=overhead/1000,net_pj=(avoided-overhead)/1000)
    steps=[]
    for w in (4,8):
        row=next(r for r in read(power/f'link{w}.csv') if r['slew_ps']=='30' and r['mask']=='0')
        ii=int(row['cycles_per_key'])
        delta=savings(w,ii,1)
        base=float(row['subtotal_pj'])
        steps.append(dict(lanes=w,cycles=ii,base_pj=base,**delta,
                          projected_pj=base-delta['net_pj'],saving_pct=100*delta['net_pj']/base))
        print(steps[-1])
    table('word_energy.csv',steps)
    checks=[]
    for r in read(OUT/'gating.csv'):
        w=int(r['lanes'])
        ticks=int(r['compute_cycles'])
        slots=int(r['slots'])
        checks.append(dict(design=r['design'],tokens=r['tokens'],stalls=r['stalls'],
                           slots=slots,cycles=ticks,**savings(w,ticks,slots)))
    assert len(checks)==20
    table('word_stalls.csv',checks)


if __name__=='__main__':
    main()
