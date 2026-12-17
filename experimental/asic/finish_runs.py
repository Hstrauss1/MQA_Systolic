"""Collect submitted runs. Recover only pinned, missing or wrongly parsed text summaries."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from native_fetch import REPO, ROOT, OUT, report
from native_inputs import FEEDBACK
from native_result import slug, summarize

sys.path.insert(0,str(ROOT/'analysis'))
from cluster_comparison import collect, read, write, main as compare
from native_report import render

FEEDBACK_RUN=49872836831
SPLIT_RUN=49886009719
STRIPE_RUN=49888354889
REPAIR_RUN=49889536474
ROOM_RUN=49894354966
LEAN_RUN=49946288280
CLOCK_RUN=49948576509
RUNS=(49860101503,49861139111,49861816407,49862441673,49864837987,
      FEEDBACK_RUN,SPLIT_RUN,STRIPE_RUN,REPAIR_RUN,ROOM_RUN,LEAN_RUN,CLOCK_RUN)
FEEDBACK_SHA='bdae57b3f21e63d95b57a290f1c929e3c7241c34'
SPLIT_SHA='a054992d5467e6ff4258f18451f0ae0918885fe7'
STRIPE_SHA='3dbe6f61c4786c921bf495d6b0be194299630a18'
REPAIR_SHA='d34bf5aa405cfe35879effdcd13c3fb1c4ef8170'
ROOM_SHA='e4c0c7b638aa0173fe13c733f3e03942939472c8'
LEAN_SHA='57d1523dee4ba20791f0c9aa184b8bcb8532bda9'
CLOCK_SHA='b617419f02d479901c29a3b9801df036be42d285'


def command(path):
    return ['gh','api',f'repos/{REPO}/actions/{path}']


def fetch(path):
    return json.loads(subprocess.check_output(command(path),timeout=60))


def extract(archive,name):
    """Never unpack files to paths supplied by the archive."""
    assert name in FEEDBACK+('stripe4',)
    with ZipFile(archive) as z:
        log=name+'-native.log'
        files=[f for f in z.infolist() if f.filename.split('/')[-1]==log]
        if not files:
            return slug(summarize(name,Path(archive).with_suffix('.missing')))
        assert len(files)==1 and files[0].file_size<256*1024*1024
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/log
            path.write_bytes(z.read(files[0]))
            return slug(summarize(name,path))


def recover(run,job,item,name):
    if name=='stripe4':
        assert job['head_sha']=={STRIPE_RUN:STRIPE_SHA,REPAIR_RUN:REPAIR_SHA}[run]
        assert item['name'].startswith('pnr-stripe4-parse_0_352410_1_0_1.238_0.0644_')
    else:
        assert run==FEEDBACK_RUN and name in FEEDBACK
        assert job['head_sha']==FEEDBACK_SHA and item['name']==f'pnr-{name}-'
    assert 0 < item['size_in_bytes'] < 512*1024*1024
    with tempfile.TemporaryDirectory() as tmp:
        archive=Path(tmp)/'route.zip'
        with archive.open('wb') as f:
            subprocess.run(command('artifacts/'+str(int(item['id']))+'/zip'),stdout=f,check=True,timeout=240)
        tag=extract(archive,name)
        if name=='stripe4':
            assert tag.startswith('power_1_352410_1_0_1.238_0.0644_') and tag.endswith('_2560')
        print('Recovered',name,tag)
        return tag


def refresh():
    compare()
    _,physical=collect()
    rows=read(OUT/'native_endpoints.csv')
    with (ROOT/'results/stationary/loop_area.csv').open() as f:
        hashes={r['case']:r['netlist_sha256'] for r in csv.DictReader(f)}
    for r in rows:
        name=r['design']
        if name in FEEDBACK:
            assert r['netlist_sha256']==hashes[name]
        if name in physical:
            n=int(physical[name]['unconstrained'])
            r['reported_unconstrained']=n
            r['unexplained']=n-int(r['mask_bit_ties'])-int(r['output_ties'])
    write('native_endpoints.csv',rows)
    (ROOT/'experimental/native-results.md').write_text(render(),encoding='utf8',newline='\n')


if __name__=='__main__':
    complete=True
    for run in RUNS:
        info=fetch(f'runs/{run}')
        assert info['head_repository']['full_name']==REPO
        assert info['head_branch']=='research/clustered-attention' and info['event']=='push'
        assert info['path']=='.github/workflows/attention-asic.yml'
        if run==SPLIT_RUN:
            assert info['head_sha']==SPLIT_SHA
        if run==FEEDBACK_RUN:
            assert info['head_sha']==FEEDBACK_SHA
        if run==STRIPE_RUN:
            assert info['head_sha']==STRIPE_SHA
        if run==REPAIR_RUN:
            assert info['head_sha']==REPAIR_SHA
        if run==ROOM_RUN:
            assert info['head_sha']==ROOM_SHA
        if run==LEAN_RUN:
            assert info['head_sha']==LEAN_SHA
        if run==CLOCK_RUN:
            assert info['head_sha']==CLOCK_SHA
        complete &= info['status']=='completed'
        report(run,fetch,recover if run in (STRIPE_RUN,REPAIR_RUN,FEEDBACK_RUN) else None)
    refresh()
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('ready='+str(complete).lower(),file=f)
