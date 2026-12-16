"""Verify completion and summarize delay components across all FPGA reports."""
import csv
from hashlib import sha256
import json
from math import isclose

from route_pe import measure, NAMES, OUT


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    rows=read('summary.csv')
    assert {r['design'] for r in rows}==set(NAMES)
    designs={}
    for row in rows:
        name=row['design']
        r=measure(name)
        assert {k:str(v) for k,v in r.items()}==row
        assert r['TRELLIS_IO']=={4:300,8:364}[r['lanes']]
        if name.startswith(('memory','serialram')):
            assert r['TRELLIS_RAMW']==0
        designs[name]=r['achieved_mhz']
    for file,tag in [('broadcast.csv','fanout'),('broadcast_wide.csv','vector')]:
        probes=read(file)
        assert sorted(int(r['columns']) for r in probes)==[196,326]
        for r in probes:
            n=tag+r['columns']
            assert r['columns']==r['min_sinks']
            assert int(r['data_bits'])==(16 if tag=='fanout' else {196:128,326:64}[int(r['columns'])])
            log=(OUT/(n+'-pnr.log')).read_text()
            assert 'Routing complete.' in log and 'Program finished normally.' in log
            designs[n]=float(r['mhz'])
    paths=[]
    for name,mhz in designs.items():
        data=json.loads((OUT/(name+'-report.json')).read_bytes())
        [freq]=data['fmax'].values()
        assert isclose(mhz,freq['achieved'])
        assert all(r['used']<=r['available'] for r in data['utilization'].values())
        digest=sha256((OUT/(name+'.config')).read_bytes()).hexdigest()
        sync=0
        for p in data['critical_paths']:
            path=p['path']
            ns=sum(s['delay'] for s in path)
            wire=sum(s['delay'] for s in path if s['type']=='routing')
            if p['from'].startswith('posedge') and p['to'].startswith('posedge'):
                sync+=1
                assert isclose(1000/ns,mhz,rel_tol=.001)
            paths.append(dict(name=name,launch=p['from'],capture=p['to'],ns=ns,route_ns=wire,
                              route_pct=100*wire/ns,start=path[0]['from']['cell'],
                              end=path[-1]['to']['cell'],config_sha256=digest))
        assert sync==1
    with (OUT/'paths.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=paths[0])
        writer.writeheader()
        writer.writerows(paths)
    print('Verified',len(designs),'routed designs and',len(paths),'reported path groups')


if __name__=='__main__':
    main()
