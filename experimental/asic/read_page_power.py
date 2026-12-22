"""Read public per-job annotations. Check provenance against the routed archive."""
import argparse
import csv
import hashlib
import json
import re
import math
from pathlib import Path
from urllib.request import Request,urlopen
from native_fetch import get, OUT, REPO, ROOT
from native_inputs import CG

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def validate(rows, partial=False):
    assert rows
    keys=set()
    for r in rows:
        name=r['name']
        assert name in CG and name=='cg_'+r['case']
        assert r['source'] in ('baseline','reuse','prefill','sustained')
        label=r['label']
        assert label in (r['source'],r['source']+'_middle')
        assert r['bridge'] in ('0','1')
        key=(name,label,r.get('view',r['bridge']))
        assert key not in keys
        keys.add(key)
        assert int(r['annotated'])==int(r['pins'])>0 and int(r['missing'])==0
        assert all(re.fullmatch(r'[a-f0-9]{64}',r[k]) for k in
                   ('verilog','spef','vcd_sha256','payload_sha256','output_sha256','log_sha256'))
        assert math.isclose(float(r['total_w']),sum(float(r[k]) for k in
            ('internal_w','switching_w','leakage_w')),rel_tol=5e-5)
        assert 0<float(r['leakage_w'])<float(r['total_w'])
        assert 0<float(r['macro_w'])<float(r['total_w'])
        stem='native_'+str(int(r['route_run']))
        route,=[x for x in read(OUT/f'{stem}.csv') if x['design']==name]
        assert route['commit']==r['sha'] and int(route['artifact'])==int(r['artifact'])
        assert (route['complete'],route['routed'],route['drvs'])==('1','1','0')
        assert r['route_tag'].startswith('pnr-'+name+'-power_1_'+route['area_um2']+'_1_0_')
        if name.startswith('cg_page') or name=='cg_expanded_cache':
            prefill=r['source']=='prefill'
            long=r['source']=='sustained'
            prefix=r['case']+('_'+r['source'] if prefill or long else '')
            vcd=ROOT/f"results/asic/{r['case']}_{r['source']}.vcd"
            assert hashlib.sha256(vcd.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==r['vcd_sha256']
            base,=[x for x in read(ROOT/f"results/asic/{prefix}_reference.csv")
                   if x['source']==('reuse' if prefill or long else r['source'])]
            assert base['output_sha256']==r['output_sha256'] and base['input_sha256']==r['payload_sha256']
            starts=list(map(int,base.get('kv_starts','').split()))
            expected=int(base['cycles'])
            if label!=r['source']:
                expected=starts[14]-starts[3] if long else starts[2]-starts[1]
            assert int(r['cycles'])==expected
            if label==r['source'] and not prefill:
                assert r['reads']==base['ram_reads'] and r['writes']==base['ram_writes']
    for name in {r['name'] for r in rows}:
        part=[r for r in rows if r['name']==name]
        assert len({r['spef'] for r in part})==len({r['verilog'] for r in part})==1
        if name.startswith('cg_page') or name=='cg_expanded_cache':
            labels={'reuse','baseline','reuse_middle','baseline_middle','prefill','sustained','sustained_middle'}
            found={r['label'] for r in part}
            assert found<=labels and (partial or labels==found)
            for label in found:
                modes={r['view']:r for r in part if r['label']==label}
                assert set(modes)=={'0','1','cap'}
                assert (modes['0']['bridge'],modes['1']['bridge'],modes['cap']['bridge'])==('0','1','1')
                assert all(float(modes[k]['period_ns'])==6 for k in ('0','1'))
                assert float(modes['cap']['period_ns'])>=6
                assert float(modes['cap']['total_w'])<=0.015,(name,label,modes['cap']['total_w'])
        else:
            assert len(part) in (4,6)


def fetch_power(run):
    info=get('runs/'+str(run))
    assert info['head_repository']['full_name']==REPO
    triggered=info['event']=='workflow_run'
    if triggered:
        assert info['head_branch']=='main'
    else:
        assert info['head_branch']=='research/clustered-attention' and info['event']=='push'
    assert info['path']=='.github/workflows/page-power.yml'
    rows=[]
    jobs=get(f'runs/{run}/jobs?per_page=60')['jobs']
    for job in jobs:
        if not job['name'].startswith('Replay '):
            continue
        name=job['name'].split()[1]
        assert name in CG
        print(name,job['status'],job['conclusion'])
        if job['conclusion']!='success':
            continue
        url=job['check_run_url']
        assert url.startswith('https://api.github.com/repos/'+REPO+'/check-runs/')
        req=Request(url+'/annotations?per_page=100',headers={'User-Agent':'MQA-Systolic-results'})
        with urlopen(req,timeout=60) as f:
            notes=json.load(f)
        part=[]
        for item in notes:
            if item.get('title')!='PagePower':
                continue
            blob=json.loads(item['message'])
            for r in blob if isinstance(blob,list) else [blob]:
                assert r['name']==name
                if triggered:
                    from page_power import RECOVERY
                    assert name=='cg_expanded_cache' and RECOVERY[int(r['route_run'])]==r['sha']
                r.update(power_run=run,power_sha=info['head_sha'],job_url=job['html_url'])
                part.append(r)
                print(name,r['label'],r.get('view',r['bridge']),round(float(r['total_w'])*1e3,4),'mW')
        assert part,(name,str(notes)[:400])
        rows.extend(part)
    if not rows:
        return
    validate(rows,partial=info['conclusion']!='success')
    rows.sort(key=lambda r:(r['name'],r['label'],r.get('view',r['bridge'])))
    path=OUT/f'page_power_{run}.csv'
    if path.is_file():
        prev=read(path)
        assert len(prev)<=len(rows)
        assert all(any(all(str(b[k])==v for k,v in a.items()) for b in rows) for a in prev)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+',type=int)
    for run in p.parse_args().runs:
        fetch_power(run)
