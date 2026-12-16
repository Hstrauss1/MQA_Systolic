"""Compare integer tiles with the same mapped area and power ceilings."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'results'
OUT = ROOT/'stationary'
FREQ = 1000/6


def rows(path, design):
    with path.open(newline='') as f:
        return {(r['source'],int(r['slew_ps']),int(r['incremental_wire_ff'])):r
                for r in csv.DictReader(f) if r['design']==design}


def operating_point(r,copies,budget):
    leakage = 1000*copies*float(r['leakage_w'])
    peak = 1000*copies*float(r['total_w'])
    assert peak>leakage and budget>leakage
    fraction = min(1.,(budget-leakage)/(peak-leakage))
    mhz = FREQ*fraction
    rate = mhz*copies/int(r['cycles'])  # independent jobs per microsecond
    power = min(budget,peak)
    return rate,mhz,power/rate


def sweep():
    tile = rows(ROOT/'asic/gated_power.csv','cached')
    paired = rows(ROOT/'asic/gated_power.csv','paired2')
    array = rows(OUT/'stripe4_power.csv','stripe4')
    assert tile.keys()==array.keys()==paired.keys() and len(array)==18
    for key in sorted(tile):
        source,slew,load = key
        a,b = tile[key],array[key]
        # Both implementations get this same capacity. Permit an unused
        # tile to be completely powered off when the cap favors one copy.
        area = 2*float(a['gated_area_um2'])
        used = float(b['gated_area_um2'])
        assert area//used==1 and used/area>.99
        assert area//float(paired[key]['gated_area_um2'])==1
        assert float(a['gated_area_um2'])+float(paired[key]['gated_area_um2'])>area
        p = 1000*float(a['total_w'])
        q = 1000*float(b['total_w'])
        leak = 1000*float(b['leakage_w'])
        clock_ratio = int(a['cycles'])/int(b['cycles'])
        for copies in (1,2):
            tie = leak+(q-leak)*copies/clock_ratio
            for label,budget in [('single',p),('pair',2*p),('both_full',max(2*p,q)),
                                 ('fixed15',15.),('fixed20',20.),('fixed25',25.),('fixed30',30.)]:
                rate0,f0,e0 = operating_point(a,copies,budget)
                rate1,f1,e1 = operating_point(b,1,budget)
                choices={'cached':operating_point(a,1,budget)[0],
                         'two_cached':operating_point(a,2,budget)[0],
                         'paired2':operating_point(paired[key],1,budget)[0]}
                best=max(choices,key=choices.get)
                yield dict(source=source,slew_ps=slew,icg_load_ff=load,
                    cached_copies=copies,striped_copies=1,area_limit_um2=area,
                    cached_area_um2=area*copies/2,striped_area_um2=used,
                    setting=label,cap_mw=budget,cached_mhz=f0,striped_mhz=f1,
                    cached_jobs_per_us=rate0,striped_jobs_per_us=rate1,
                    best_control=best,best_control_jobs_per_us=choices[best],
                    rate_vs_best=rate1/choices[best],
                    relative_rate=rate1/rate0,cached_nj=e0,striped_nj=e1,
                    relative_energy=e1/e0,tie_vs_full_cached_mw=tie,
                    extra_stripe_clocks_to_tie=(rate1/rate0-1)*int(b['cycles']),
                    max_stripe_nominal_mw_to_tie=leak+(budget-leak)*FREQ/(rate0*int(b['cycles'])))


if __name__=='__main__':
    records=list(sweep())
    with (OUT/'stripe_budget.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    pair=[r for r in records if r['cached_copies']==2 and r['setting']=='pair']
    print('Paired nominal caps, rate bounds',min(r['relative_rate'] for r in pair),
          max(r['relative_rate'] for r in pair))
    for r in records:
        if r['source']=='reuse' and r['slew_ps']==30 and r['icg_load_ff']==0:
            print(r['cached_copies'],r['setting'],r['relative_rate'],r['relative_energy'])
