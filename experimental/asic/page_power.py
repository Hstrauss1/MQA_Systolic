"""Retrieve pinned route evidence and publish compact, verifiable power records."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile

from native_inputs import CG, DEST, OUT
from native_fetch import REPO


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def api(path):
    return ['gh','api',f'repos/{REPO}/actions/{path}']


RECOVERY = {51087609863:'67173f64e7c7c90dba542d85d63483e96f442ec8',
            51087671716:'2e2fdfe6ac66d5233dbd4aead2e538d01d54c59d'}


def batch():
    if os.environ.get('GITHUB_EVENT_NAME')=='workflow_run':
        event=json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_bytes())['workflow_run']
        run=int(event['id'])
        assert event['conclusion']=='success' and event['head_sha']==RECOVERY[run]
        assert event['head_repository']['full_name']==REPO
        return {'cg_expanded_cache':[run,RECOVERY[run]]}
    return json.loads((DEST.parent/'power-batch.json').read_bytes())


def stage(name):
    assert name in CG
    run,rev=batch()[name]
    info=json.loads(subprocess.check_output(api(f'runs/{run}')))
    assert info['head_sha']==rev and info['event']=='push'
    assert info['head_repository']['full_name']==REPO
    assert info['path']=='.github/workflows/attention-asic.yml'
    assert info['head_branch']=='research/clustered-attention'
    arts=json.loads(subprocess.check_output(api(f'runs/{run}/artifacts?per_page=100')))['artifacts']
    matches=[a for a in arts if a['name'].startswith('pnr-'+name+'-power_1_')]
    assert len(matches)==1,[a['name'] for a in arts]
    a,=matches
    assert not a['expired'] and a['size_in_bytes']<500*1024*1024
    tag=a['name'].split('-',2)[2].split('_')
    assert tag[3:5]==['1','0']
    meta=json.loads((DEST/f'{name}.json').read_bytes())
    top=meta['top']
    assert re.fullmatch(r'[a-z0-9_]+',top)
    out=OUT/'runs'/name
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        arc=Path(tmp)/'evidence.zip'
        with arc.open('wb') as f:
            subprocess.run(api("artifacts/"+str(int(a['id']))+"/zip"),stdout=f,check=True,timeout=300)
        if a.get('digest'):
            assert a['digest']=='sha256:'+digest(arc)
        with ZipFile(arc) as z:
            for file in ('routed.v','routed.spef'):
                entry,=[i for i in z.infolist() if i.filename.endswith(f'/{name}/{file}')]
                assert 0<entry.file_size<700*1024*1024
                (out/file).write_bytes(z.read(entry))
    evidence=dict(name=name,route_run=run,sha=rev,artifact=a['id'],route_tag=a['name'],
         verilog=digest(out/'routed.v'),spef=digest(out/'routed.spef'))
    print('ROUTE',evidence)
    (out/'route.json').write_text(json.dumps(evidence,indent=2)+'\n')
    if os.environ.get('GITHUB_ENV'):
        with open(os.environ['GITHUB_ENV'],'a') as f:
            print('ASIC_TOP='+top,file=f)


def summarize(name):
    out=OUT/'runs'/name
    route=json.loads((out/'route.json').read_bytes())
    records=[]
    with (out/'activity.csv').open() as f:
        activity=list(csv.DictReader(f))
    for r in activity:
        for view in ('0','1','cap'):
            bridge='1' if view=='cap' else view
            label=r['label']
            log=(out/f'{label}-{view}.log').read_text(errors='replace')
            assert f'PAGE_START {name} ' in log and f' {label} RAM_BRIDGE {bridge}' in log
            coverage=re.findall(r'(?m)^PAGE_COVERAGE (\w+) (\d+) (\d+)',log)
            assert len(coverage)==4
            match,=re.findall(r'(?m)^PAGE_POWER (.+)$',log)
            pins,miss,i,s,l,t=match.split()
            assert int(pins)+int(miss)==int(r['pins'])
            assert sum(int(x) for k,x,y in coverage)==int(pins)
            assert sum(int(y) for k,x,y in coverage)==int(miss)
            assert math.isclose(float(i)+float(s)+float(l),float(t),rel_tol=5e-5)
            assert float(t)>float(l)>0 and min(float(i),float(s))>0
            def component(c):
                return re.search(r'(?m)^PAGE_'+c+' (.+)$',log)[1].split()[-1]
            period=re.search(r'(?m)^PAGE_PERIOD (\S+)',log)[1] if view=='cap' else '6.0'
            row=dict(**r,**route,view=view,period_ns=period,bridge=bridge,annotated=pins,missing=miss,internal_w=i,
                     switching_w=s,leakage_w=l,total_w=t,macro_w=component('MACRO'),
                     clock_w=component('CLOCK'),log_sha256=hashlib.sha256(log.encode()).hexdigest())
            records.append(row)
        print('::notice title=PagePower::'+json.dumps(records[-3:],separators=(',',':')))
    with (out/'page_power.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    assert all(r['missing']=='0' for r in records),'Unresolved pin annotations'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('stage','summarize'))
    p.add_argument('name',choices=CG)
    a=p.parse_args()
    (stage if a.action=='stage' else summarize)(a.name)
