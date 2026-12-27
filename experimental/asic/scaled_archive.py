"""Pin the two routed archives to the same SHA. Never run files from an upload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile

REPO='Hstrauss1/MQA_Systolic'
BASE=Path('results/asic')
REV='20936a2d2195fcae7d3ff4816a3ad45afd2f6111'
RUNS={'kvphy':(51202282493,'main'),'kvbase':(51202282532,'research/clustered-attention')}
NETLISTS={'kvphy':'6a28ca381beebaecac49d6e4d80d4971c71d85f3bfb4ae5cd5bad84abac9d489',
          'kvbase':'ba66b129d47df3f4d851513505380c75b3a1f255dc75c3e32e8d771fb9fb3559'}
PHYSICAL={'kv_map.py':'d853a4d446d2ecd5fe79c3277f90275092fce2888d443630a429afaf1a6a9b37',
          'flow.tcl':'a8fdf6b5bf56dd93f7324a93a83cfe078758e980c69acebd5e7e730a24e4bb95',
          'constraints.sdc':'d3e3385b383e1fce5740ec945d3e6196f1550e03ba87e2719816fdc17cabdb1b',
          'platform.sha256':'6485e022c7fb555631231c8a3eb267ae2b0a5e5f58009c78027619a60e1a32ea'}


def api(path):
    return ['gh','api',f'repos/{REPO}/actions/{path}']


def stage(top):
    # Opt in only on a push with byte-identical verified physical inputs.
    # Explicit dispatch always rebuilds. Expired archives do not block jobs.
    if os.getenv('GITHUB_EVENT_NAME')!='push' or os.getenv('GITHUB_REPOSITORY')!=REPO:
        return
    for path,sha in PHYSICAL.items():
        if hashlib.sha256(Path(__file__).with_name(path).read_bytes()).hexdigest()!=sha:
            return
    run,branch=RUNS[top]
    meta=json.loads(subprocess.check_output(api(f'runs/{run}')))
    assert meta['head_sha']==REV and meta['event']=='push'
    assert meta['head_branch']==branch and meta['head_repository']['full_name']==REPO
    assert meta['path']=='.github/workflows/kv-route.yml'
    if meta['status']!='completed':
        return
    assets=json.loads(subprocess.check_output(api(f'runs/{run}/artifacts?per_page=100')))
    matches=[r for r in assets['artifacts'] if r['name']==f'route-{top}' and not r['expired']]
    if not matches:
        return
    asset,=matches
    assert asset['size_in_bytes']<600*1024**2
    folder=BASE/'runs'/top
    folder.mkdir(parents=True,exist_ok=True)
    dests={f'runs/{top}/routed.v':folder/'routed.v',f'runs/{top}/routed.spef':folder/'routed.spef',
           f'{top}-native.log':BASE/f'{top}-native.log'}
    evidence=dict(top=top,sha=REV,run=run,artifact=asset['id'])
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'route.zip'
        with path.open('wb') as f:
            subprocess.run(api(f"artifacts/{int(asset['id'])}/zip"),stdout=f,timeout=420,check=True)
        if asset.get('digest'):
            assert 'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()==asset['digest']
        with ZipFile(path) as z:
            archive,=[i for i in z.infolist() if i.filename.split('/')[-1]==f'{top}-map.json']
            assert archive.file_size<32768
            expected=json.loads(z.read(archive))
            assert expected['physical_sha256']==NETLISTS[top] and expected['top']==top
            files=expected['source_sha256']
            assert {f'experimental/rtl/{k}.v' for k in (top,'fp32_math','fp32_exp_pipe','score_vpu','sram_blackbox')}<=files.keys()
            for name,digest in files.items():
                assert name.startswith(('experimental/rtl/','results/asic/platform/')) and '..' not in Path(name).parts
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
                    print('Input changed, starting a fresh route',name)
                    return
            evidence['physical_sha256']=NETLISTS[top]
            (BASE/f'{top}-map.json').write_bytes(z.read(archive))
            for suffix,target in dests.items():
                entry,=[i for i in z.infolist() if i.filename==suffix or i.filename.endswith('/'+suffix)]
                assert 0<entry.file_size<1024**3
                data=z.read(entry)
                target.write_bytes(data)
                evidence[suffix]=hashlib.sha256(data).hexdigest()
    log=(BASE/f'{top}-native.log').read_text(errors='replace')
    assert 'ASIC_ROUTE 1 DRVS 0' in log and 'ASIC_EXTRACTED_TIMING' in log
    (folder/'archive.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(evidence)
    with open(os.environ['GITHUB_ENV'],'a') as f:
        print('REUSE_LAYOUT=1',file=f)


def report(top):
    folder=BASE/'runs'/top
    row=json.loads((folder/'settled.json').read_text())
    if (folder/'archive.json').exists():
        row.update(run=RUNS[top][0],sha=REV)
    else:
        row.update(run=int(os.environ['GITHUB_RUN_ID']),sha=os.environ['GITHUB_SHA'])
    for label in ('standard','sensitivity'):
        log=(folder/(label+'.log')).read_text(errors='replace')
        power,=re.findall(r'(?m)^PAGE_POWER (.+)$',log)
        count,lost,*values=power.split()
        assert int(count)==row['pins'] and int(lost)==0,(count,lost,row['pins'])
        row[label]=list(map(float,values))
        assert abs(sum(row[label][:3])/row[label][3]-1)<.001
        row[label+'_macro_w']=float(re.search(r'(?m)^PAGE_MACRO (.+)$',log)[1].split()[-1])
    print('::notice title=Settled pins::'+json.dumps(row,separators=(',',':')))
    (folder/'switching.json').write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('stage','report'))
    parser.add_argument('top',choices=RUNS)
    args=parser.parse_args()
    (stage if args.mode=='stage' else report)(args.top)
