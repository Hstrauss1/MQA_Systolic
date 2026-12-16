"""Cross-check mapped evidence without requiring a toolchain or weights."""
from collections import defaultdict
import csv
import hashlib
import json
import math

from activity_compare import OUT,FREQ,GROUPS
from equal_power import parse, compare


def read(filename):
    with (OUT/filename).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def digest(filename):
    return hashlib.sha256((OUT/filename).read_bytes()).hexdigest()


def main():
    ref={}
    for table in ('rtl.csv','rtl_pair.csv','rtl_many.csv'):
        for r in read(table):
            if r['tokens']=='8':
                row=ref.setdefault(r['source'],{})
                for k,v in r.items():
                    assert row.setdefault(k,v)==v
    assert set(ref)=={'baseline','reuse'}
    all_names={d for b,c in GROUPS.items() for d in (b,*c)}
    gates=defaultdict(list)
    for r in read('gated_banks.csv'):
        gates[r['design'],r['source']].append(r)
    for name in all_names:
        meta=json.loads((OUT/(name+'_map.json')).read_text())
        original=digest(name+'.v')
        assert meta['netlist']==original
        changed=digest('gated_'+name+'.v')
        rows=read(name+'_activity.csv')
        assert sorted(r['source'] for r in rows)==sorted(ref)
        for r in rows:
            base=ref[r['source']]
            bench={'direct':'paired','banked':'linked'}.get(name,name)
            assert r['cycles']==r['sampled_cycles']==base[bench+'_cycles']
            assert r['output_sha256']==base['output_sha256']
            assert float(base[bench+'_error'])<1e-6
            banks=gates[name,r['source']]
            assert len(banks)==len(set(b['bank'] for b in banks))==meta['macros']
            for b in banks:
                assert b['orig_sha256']==original and b['gated_sha256']==changed
                assert b['sampled_cycles']==r['cycles']
            for field in ('reads','writes'):
                assert sum(int(b[field]) for b in banks)==int(r['ram_'+field])
    points=0
    for prefix in ('activity','gated_activity'):
        rows=read(prefix+'_budgets.csv')
        info={r['design']:r for r in read(prefix+'_summary.csv')}
        check_budgets(rows,info)
        points+=len(rows)
    jobs=[]
    for name in ('linked','cached'):
        log=(OUT/(name+'-power.log')).read_text(errors='replace')
        jobs.append(parse(log[:log.rfind('\n')+1],name))
    paired=compare(*jobs)
    assert paired and len(paired)%2==0
    print('PASS',len(all_names),'maps,',len(gates),'gate traces,',points,
          'budget points and',len(paired)//2,'common complete power stages')


def check_budgets(rows,info):
    assert len(rows)==sum(map(len,GROUPS.values()))*6*5
    for row in rows:
        rate=[]
        for prefix,label in [('base_','baseline'),('dut_','candidate')]:
            d=info[row[label]]
            n=int(row[prefix+'copies'])
            f=float(row[prefix+'mhz'])
            assert 0<f<=FREQ
            assert n*float(d['area_um2'])<=float(row['area_cap_um2'])+1e-6
            watts=n*(float(d['leakage_w'])+f*float(d['dynamic_w'])/FREQ)
            assert math.isclose(1000*watts,float(row[prefix+'peak_job_mw']))
            assert 1000*watts<=float(row['power_cap_mw'])+1e-6
            rate.append(n*f/int(d['cycles']))
        assert math.isclose(rate[1]/rate[0],float(row['throughput_ratio']))


if __name__=='__main__':
    main()
