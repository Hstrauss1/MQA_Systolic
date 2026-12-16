"""Audit connected projections, optional costs and isolation break-even."""
from collections import Counter
from itertools import product

from experiment_linked import H, LENGTHS, NS, OUT, ROOT, WIDTHS, profile, read, write


def main():
    costs=profile()
    broadcast = {r['design']: r for r in read(OUT/'broadcast.csv')}
    assert all(int(r['over_cap'])==int(r['clipped'])==0 for r in broadcast.values())
    assert all(float(r['register_to_register'])<NS for r in broadcast.values())
    gates = {int(r['lanes']):r for r in read(OUT/'word_energy.csv')}
    cases = read(OUT/'replay.csv')
    assert len(cases)==270
    keys=['tokens','cap_mm2','lanes','bw','policy']
    def key(r):
        return tuple(r[f] for f in keys)
    full={key(r):r for r in cases if r['interval']!='117'}
    energy={key(r):r for r in read(OUT/'array_energy.csv')}
    assert len(full)==len(energy)==180 and full.keys()==energy.keys()
    for r in cases:
        w,c,n,cap,cycles,ii=(int(r[k]) for k in ('lanes','cols','tokens','cap_mm2','cycles','interval'))
        area=(H*(costs[f'edge{w}']+(c-1)*costs[f'link{w}'])+c*costs[f'kv{w}'])/1e9
        assert area==float(r['area_mm2']) and area<=cap
        assert (area+(H*costs[f'link{w}']+costs[f'kv{w}'])/1e9)>cap
        assert cycles*NS==round(float(r['time_ms'])*1e6)
        assert H*n*(n+1)//2==int(r['active'])
        assert sum(int(r[k]) for k in ('active','masked','bubbles'))==int(r['slots'])*H*c
        if r['policy']=='spill':
            tiles=(n+c-1)//c
            assert int(r['tiles'])==tiles
            assert int(r['slots'])==(n+c-1)*tiles-c*tiles*(tiles-1)//2
            assert int(r['kv_load_cycles'])==n*128//w
        if r['interval']=='117':
            continue
        e=energy[key(r)]
        assert e['cycles']==r['cycles']
        assert 0<float(e['word_gated_j'])<float(e['masked_bubble_data_j'])
        assert abs(float(e['word_gated_w'])*cycles*NS/1e9-float(e['word_gated_j']))<1e-10
    winners=read(OUT/'winners.csv')
    assert len(winners)==60
    for row in winners:
        for w in WIDTHS:
            ii=115 if w==4 else (117 if row['port_B_cycle']=='256' else 71)
            matching=[r for r in cases if all(r[k]==row[k] for k in ('cap_mm2','tokens','bw'))
                      and int(r['lanes'])==w and int(r['interval'])==ii]
            assert len(matching)==3
            best=min(matching,key=lambda r:int(r['cycles']))
            assert best['time_ms']==row[f'ms{w}'] and best['policy']==row[f'policy{w}']
    print('Winners by port',Counter((r['port_B_cycle'],4 if float(r['c4_speedup'])>1 else 8) for r in winners))
    # Price gate cells and broadcast buffers at the selected 580 mm² budget.
    out=[]
    for t,w in product(LENGTHS,WIDTHS):
        rows=[r for r in full.values() if r['cap_mm2']=='580' and r['bw']=='512' and
              int(r['tokens'])==t and int(r['lanes'])==w]
        r=min(rows,key=lambda r:int(r['cycles']))
        c=int(r['cols'])
        area=float(r['area_mm2'])+(c*float(broadcast[f'link{w}']['added_um2'])+
              (c-1)*H*float(gates[w]['area_added_um2']))/1e6
        assert area<=580
        e=energy[key(r)]
        out.append(dict(tokens=t,lanes=w,cols=c,area_with_gates_and_broadcast_mm2=area,
                        policy=r['policy'],tiles=r['tiles'],time_ms=r['time_ms'],dram_bytes=r['dram_bytes'],
                        useful_fraction=r['useful_fraction'],base_j=e['masked_bubble_data_j'],
                        gated_j=e['word_gated_j'],gated_w=e['word_gated_w']))
    write(OUT/'design_points.csv',out)
    def slot(name):
        return {int(r['mask']):float(r['subtotal_pj']) for r in
                read(ROOT/f'results/power/internal/{name}.csv') if r['slew_ps']=='30'}
    orig,quiet=slot('link4'),slot('quiet4')
    cost=quiet[0]-orig[0]
    saving=orig[1]-quiet[1]
    assert cost>0 and saving>0
    print('Break-even inactive share',cost/(cost+saving))
    out=[]
    for r in full.values():
        if r['lanes']!='4':
            continue
        a,m,b=(int(r[k]) for k in ('active','masked','bubbles'))
        # Quantify the sensitivity to bubble data. Never assume an empty
        # slot has exactly the same inputs as a masked but occupied slot.
        e=energy[key(r)]
        cols=int(r['cols'])
        assert (a+m)%cols==0 and b%cols==0
        # Every real injection updates the edge PE, so every masked
        # operation occurs in a buffered position.
        active_cost=(a-(a+m)//cols)*cost
        mask_gain=m*saving
        bubble_gain=(b-b//cols)*saving
        # Include additional leakage in time outside issued slots.
        overhead=(float(read(OUT/'quiet4_power.csv')[0]['leakage_uw'])-
                  float(read(OUT/'link4_power.csv')[0]['leakage_uw']))
        idle=int(r['cycles'])-int(r['slots'])*int(r['interval'])
        idle_cost=overhead*idle*NS*(cols-1)*H/1000
        sb=(mask_gain-active_cost-idle_cost)/1e12
        sm=sb+bubble_gain/1e12
        out.append(dict(**{k:r[k] for k in keys},masked_fraction=m/(a+m),empty_fraction=b/(a+m+b),
                   saving_j_no_bubble_credit=sb,saving_j_masked_bubbles=sm,
                   pct_no_bubble_credit=sb/float(e['no_bubble_data_j'])*100,
                   pct_masked_bubbles=sm/float(e['masked_bubble_data_j'])*100))
    write(OUT/'isolation_sensitivity.csv',out)


if __name__=='__main__':
    main()
