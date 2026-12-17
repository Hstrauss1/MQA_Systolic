"""Read public CI evidence for this repository without credentials or log scraping."""
import argparse
import csv
import json
from pathlib import Path
import re
import time
from urllib.request import Request,urlopen

REPO='Hstrauss1/MQA_Systolic'
ROOT=Path(__file__).resolve().parents[2]
API='https://api.github.com/repos/'+REPO+'/actions/'
OUT=ROOT/'results/cluster'


def get(api):
    url=API+api+('&' if '?' in api else '?')+'poll='+str(int(time.time()//60))
    with urlopen(Request(url,headers={'Accept':'application/vnd.github+json','User-Agent':'MQA-Systolic-results'}),timeout=30) as f:
        return json.load(f)


def report(run,fetch=get,recover=None):
    base='runs/'+str(run)
    jobs=fetch(base+'/jobs?per_page=60')['jobs']
    by_name={}
    for job in jobs:
        if not job['name'].startswith('OpenROAD '):
            continue
        name=job['name'].split(' ')[-1]
        assert re.fullmatch('[a-z0-9_]+',name)
        steps=job['steps']
        marker=next((s['name'] for s in steps if s['conclusion']=='failure'),None)
        current=next((s['name'] for s in steps if s['status']=='in_progress'),None)
        print(name,job['conclusion'] or job['status'],marker or current or '')
        by_name[name]=job
    artifacts=fetch(base+'/artifacts?per_page=60')['artifacts']
    groups={'native':[], 'energy':[]}
    for item in artifacts:
        ident=item['name']
        if not ident.startswith(('pnr-','energy-')):
            continue
        prefix,name,values=ident.split('-',2)
        if name not in by_name:
            continue
        if recover and prefix=='pnr' and (not values or (name=='stripe4' and values.startswith('parse_0_'))):
            values=recover(run,by_name[name],item,name)
        if not values:
            print('Missing summary for',ident,'- retain raw log for recovery')
            continue
        data=values.split('_')
        keys=('stage','complete','area_um2','routed','drvs','setup_ns','hold_ns',
              'internal_w','switching_w','leakage_w','total_w','unconstrained')
        if prefix=='energy':
            keys=('netlist','area_um2','cycles','gates','reads','writes','leakage_w',
                  'baseline_w','reuse_w','ungated_baseline_w','ungated_reuse_w')
        if len(data)!=len(keys):
            raise ValueError(ident)
        row=dict(zip(keys,data))
        job=by_name[name]
        row.update(design=name,commit=job['head_sha'],run=run,job_url=job['html_url'],
                   artifact=item['id'],conclusion=job['conclusion'] or job['status'])
        if prefix=='energy':
            assert re.fullmatch('[0-9a-f]{64}',row['netlist'])
            for key in keys:
                if key.endswith('_w'):
                    row[key]=int(row[key])/1e9
            assert 0 < row['leakage_w'] < min(row['baseline_w'], row['reuse_w'])
            print(name,row['area_um2'],row['cycles'],row['baseline_w'],row['reuse_w'])
        else:
            print(ident)
        if row.get('complete')=='1':
            assert row['stage']=='power' and row['routed']=='1' and row['drvs']=='0'
            assert abs(sum(float(row[f+'_w']) for f in ('internal','switching','leakage'))-
                       float(row['total_w']))<float(row['total_w'])*0.0001
        groups['energy' if prefix=='energy' else 'native'].append(row)
    for prefix,rows in groups.items():
        if not rows:
            continue
        assert len(set(r['design'] for r in rows))==len(rows)
        OUT.mkdir(exist_ok=True,parents=True)
        path=OUT/f'{prefix}_{run}.csv'
        if path.exists():
            with path.open() as f:
                stored=list(csv.DictReader(f))
                saved={r['design'] for r in stored}
            verified={r['artifact']:r for r in stored if r.get('complete')=='1'}
            rows=[verified.get(str(r['artifact']),r) if r.get('stage')=='parse' else r for r in rows]
            if saved-set(r['design'] for r in rows):
                print('Ignoring a partial reply for',path.name)
                continue
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(sorted(rows,key=lambda r:r['design']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('runs',type=int,nargs='*')
    args=cli.parse_args()
    if not args.runs:
        for r in get('workflows/attention-asic.yml/runs?per_page=8')['workflow_runs']:
            print(r['id'],r['status'],r['conclusion'],r['head_sha'][:10])
    for run in args.runs:
        report(run)
