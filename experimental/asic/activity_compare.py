"""Compare throughput within explicit equal mapped area and power ceilings.

One active array per same-size core is the primary experiment. Multiple
replicas are independent workloads ignoring inter-array traffic and routing.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from equal_power import save

OUT=Path(__file__).resolve().parents[2]/'results/asic'
FREQ=1000/6
GROUPS={'cached':('linked','banked'),'rolling':('paired','direct'),
        'rolling2':('linked','banked','paired2')}


def data_for(name):
    with (OUT/(name+'_activity.csv')).open() as f:
        rows=list(csv.DictReader(f))
    assert sorted(r['source'] for r in rows)==['baseline','reuse']
    area=json.loads((OUT/(name+'_map.json')).read_text())['area_um2']
    for r in rows:
        assert r['design']==name and int(r['sampled_cycles'])==int(r['cycles'])
        assert math.isclose(float(r['dynamic_w'])+float(r['leakage_w']),float(r['total_w']))
        energy=sum(float(v) for k,v in r.items() if k.endswith('_fj_cycle'))
        assert math.isclose(energy*FREQ*1e-9,float(r['dynamic_w']))
    assert len(set(r['cycles'] for r in rows))==1
    assert len(set(r['leakage_w'] for r in rows))==1
    return dict(design=name,area_um2=area,cycles=int(rows[0]['cycles']),
                leakage_w=float(rows[0]['leakage_w']),
                dynamic_w=max(float(r['dynamic_w']) for r in rows),
                ref_w=max(float(r['total_w']) for r in rows),
                mean_energy_nj=sum(float(r['total_w'])*int(r['cycles'])*6 for r in rows)/2,
                hashes={r['source']:r['output_sha256'] for r in rows})


def best(d,area,cap):
    # Only instantiated copies consume leakage. Limit F to the design target.
    opts=[]
    for copies in range(1,math.floor((area+1e-7)/d['area_um2'])+1):
        mhz=FREQ*min(1,(cap/copies-d['leakage_w'])/d['dynamic_w'])
        if mhz<=0:
            continue
        watts=copies*(d['leakage_w']+mhz/FREQ*d['dynamic_w'])
        assert watts<=cap+1e-10 and copies*d['area_um2']<=area+1e-7
        opts.append(dict(copies=copies,mhz=mhz,peak_job_mw=1000*watts,
                         latency_us=d['cycles']/mhz,jobs_per_s=copies*mhz*1e6/d['cycles']))
    return max(opts,key=lambda o:o['jobs_per_s'])


def gated(data):
    """Use the same envelope and frequency ceiling with integrated SRAM gates."""
    with (OUT/'gated_power.csv').open() as f:
        sample=[r for r in csv.DictReader(f) if float(r['slew_ps'])==30
                and float(r['incremental_wire_ff'])==0]
    for name,d in data.items():
        rows=[r for r in sample if r['design']==name]
        assert len(rows)==2
        assert {r['source']:r['sha256'] for r in rows}==d['hashes']
        assert all(int(r['cycles'])==d['cycles'] for r in rows)
        d.update(area_um2=float(rows[0]['gated_area_um2']),
                 leakage_w=float(rows[0]['leakage_w']),
                 dynamic_w=max(float(r['dynamic_w']) for r in rows),
                 ref_w=max(float(r['total_w']) for r in rows),
                 mean_energy_nj=sum(float(r['gated_nj']) for r in rows)/2)
        assert math.isclose(d['ref_w'],d['leakage_w']+d['dynamic_w'])


def evaluate(data):
    rows=[]
    for baseline,candidates in GROUPS.items():
        ref=data[baseline]
        area=max(data[x]['area_um2'] for x in (baseline,*candidates))
        for name in candidates:
            dut=data[name]
            assert dut['hashes']==ref['hashes']
            for k in (1,2,4,8,16,32):
                for fraction in (.6,.8,1,1.2,1.4):
                    # Same cap and same occupied-cell budget, across all designs in group.
                    cap=ref['ref_w']*k*fraction
                    a,b=(best(x,k*area,cap) for x in (ref,dut))
                    row=dict(baseline=baseline,candidate=name,blocks=k,power_fraction=fraction,
                             area_cap_um2=k*area,power_cap_mw=cap*1000,
                             **{'base_'+p:v for p,v in a.items()},
                             **{'dut_'+p:v for p,v in b.items()},
                             throughput_ratio=b['jobs_per_s']/a['jobs_per_s'],
                             latency_saving=1-b['latency_us']/a['latency_us'],
                             energy_ratio_6ns=dut['mean_energy_nj']/ref['mean_energy_nj'])
                    if k==1:
                        assert a['copies']==b['copies']==1
                        assert math.isclose(1/row['throughput_ratio'],1-row['latency_saving'])
                    rows.append(row)
    return rows


def main(use_gates=False):
    data={d:data_for(d) for d in dict.fromkeys(d for a,b in GROUPS.items() for d in (a,*b))}
    prefix='gated_activity' if use_gates else 'activity'
    if use_gates:
        gated(data)
    rows=evaluate(data)
    thresholds=[]
    for name,d in data.items():
        print(name,'area %.1f um2, %.3f mW max, %.2f nJ mean' %
              (d['area_um2'],d['ref_w']*1000,d['mean_energy_nj']))
    for r in rows:
        if r['blocks']==1 and r['power_fraction']==1:
            ref=data[r['baseline']]
            d=data[r['candidate']]
            required=FREQ*d['cycles']/ref['cycles']
            allowed=(ref['ref_w']-d['leakage_w'])*FREQ/required
            thresholds.append(dict(baseline=r['baseline'],candidate=r['candidate'],
                                   required_mhz=required,above_6ns_target=int(required>FREQ),
                                   max_dynamic_w_at_ref=allowed,
                                   dynamic_reduction_needed=max(0,1-allowed/d['dynamic_w']),
                                   max_cycles_at_cap=ref['cycles']*r['dut_mhz']/FREQ,
                                   cycles_to_save_for_win=max(0,1+d['cycles']-math.ceil(
                                       ref['cycles']*r['dut_mhz']/FREQ))))
            print('%(candidate)s vs %(baseline)s @ %(power_cap_mw).3f mW, '
                  '%(dut_mhz).2f vs %(base_mhz).2f MHz, %(dut_latency_us).3f vs '
                  '%(base_latency_us).3f us, %(throughput_ratio).5fx, energy ratio %(energy_ratio_6ns).4f' % r)
    save(OUT/(prefix+'_summary.csv'),[{k:v for k,v in d.items() if k!='hashes'} for d in data.values()])
    save(OUT/(prefix+'_budgets.csv'),rows)
    save(OUT/(prefix+'_thresholds.csv'),thresholds)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gated',action='store_true')
    main(cli.parse_args().gated)
