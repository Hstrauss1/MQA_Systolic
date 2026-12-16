"""Join the four-column RTL cycle measurements with uniform power scenarios."""
import csv
from collections import defaultdict
from math import isclose
from equal_power import BASE,save
from check_flow import check


def rtl_cases():
    rows=defaultdict(dict)
    with (BASE.parent/'cached/paired.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['design']!='b4' or r['relay'] not in ('rolling','sram'):
                continue
            key=(r['case'],int(r['stalls']))
            shape=tuple(int(r[k]) for k in ('lanes','heads','positions','tokens','pairs_per_beat'))
            check(shape==(4,1,4,8,4),'unexpected b4 shape')
            check(r['relay'] not in rows[key],'duplicate case')
            rows[key][r['relay']]=r
    check(len(rows)==5,'expected five matched b4 cases')
    for (case,stalls),pair in rows.items():
        a,b=pair['rolling'],pair['sram']
        check(a['state_sha256']==b['state_sha256'] and a['state_words']==b['state_words']=='1040',
              'rolling and paired outputs differ')
        yield dict(case=case,stalls=stalls,rolling_cycles=int(a['cycles']),
                   paired_cycles=int(b['cycles']),state_sha256=a['state_sha256'])


def scenarios():
    rows=defaultdict(dict)
    with (BASE/'liberty_rolling_vs_paired.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            key=tuple(float(r[k]) for k in ('activity','characterization_ps','characterization_ff'))
            check(r['design'] not in rows[key],'duplicate scenario')
            rows[key][r['design']]=r
    check(len(rows)==15,'expected 15 power sensitivities')
    for (activity,ps,ff),pair in rows.items():
        a,b=pair['rolling'],pair['paired']
        check(a['macros']=='28' and b['macros']=='34','wrong array maps')
        check(a['budget_w']==b['budget_w'] and a['reference_mhz']==b['reference_mhz'],'budget mismatch')
        for row in (a,b):
            modeled=float(row['leakage_w'])+float(row['dynamic_w'])*float(row['power_mhz'])/float(row['reference_mhz'])
            check(isclose(modeled,float(row['budget_w'])),'power cap mismatch')
        yield dict(activity=activity,characterization_ps=ps,characterization_ff=ff,
                   reference_mhz=float(a['reference_mhz']),budget_w=float(a['budget_w']),
                   rolling_ref_w=float(a['total_w']),paired_ref_w=float(b['total_w']),
                   rolling_power_mhz=float(a['power_mhz']),paired_power_mhz=float(b['power_mhz']),
                   rolling_um2=float(a['area_um2']),paired_um2=float(b['area_um2']),
                   paired_mhz_in_rolling_area=float(b['power_mhz_at_matched_area']))


def join(case,scenario):
    a,b=case['rolling_cycles'],case['paired_cycles']
    f,g=scenario['rolling_power_mhz'],scenario['paired_power_mhz']
    ref=scenario['reference_mhz']
    area_ratio=scenario['rolling_um2']/scenario['paired_um2']
    # MHz is cycles/us. One job handles all eight input tokens.
    return dict(**case,**scenario,paired_cycle_reduction=1-b/a,
                required_reduction_at_equal_power=1-g/f,
                rolling_power_only_us=a/f,paired_power_only_us=b/g,
                rolling_ref_nj=1000*scenario['rolling_ref_w']*a/ref,
                paired_ref_nj=1000*scenario['paired_ref_w']*b/ref,
                paired_over_rolling_rate_fixed_clock=a/b,
                paired_over_rolling_rate_per_area_fixed_clock=(a/b)*area_ratio,
                paired_over_rolling_rate_equal_power=a*g/(b*f),
                paired_over_rolling_rate_equal_power_area=(a/b)*area_ratio*
                    scenario['paired_mhz_in_rolling_area']/f)


if __name__=='__main__':
    cases=list(rtl_cases())
    points=list(scenarios())
    rows=[join(c,p) for c in cases for p in points]
    save(BASE/'paired_sensitivity.csv',rows)
    print('Five matched RTL cases x 15 uniform scenarios =',len(rows),'power-only projections')
    for k in rows[0]:
        if k.startswith('paired_over_rolling_rate'):
            ratios=[r[k] for r in rows]
            print(k,'paired wins',sum(v>1 for v in ratios),'range',min(ratios),max(ratios))
