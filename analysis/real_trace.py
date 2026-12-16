"""Verify and replay public Azure prompt sizes. No prompt text is present."""
import argparse
import csv
import hashlib
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from urllib.request import urlopen

from experiment_linked import geometry, profile, replay_linked
from experiment_width import ROOT, read, write

DEST = ROOT/'results/real'
REV = '77ed9f007086c68a9780a2091a1259523fef508d'
BASE = f'https://raw.githubusercontent.com/Azure/AzurePublicDataset/{REV}/data/'
DIGEST = {
    'code':'54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6',
    'conv':'2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8',
}
DESIGNS = {4:(187,115),8:(141,71)}


def histogram(download=False):
    DEST.mkdir(parents=True,exist_ok=True)
    # A clean checkout carries derived frequencies only. Never bypass the
    # source hash check if any original file is present or explicitly requested.
    if not download and not any((DEST/f'{t}.csv').exists() for t in DIGEST):
        path=DEST/'lengths.csv'
        digest=hashlib.sha256(path.read_text(encoding='ascii').encode('ascii')).hexdigest()
        if digest!='b2511229251cae5494ded378f4df371cce4ea7d940ba882d9feca8f24520ad3d':
            raise ValueError('Unexpected frequency table. Retry real_trace.py --download --verify-only')
        return [{k:int(v) for k,v in r.items()} for r in read(path)]
    counts = {}
    for tag,digest in DIGEST.items():
        path = DEST/f'{tag}.csv'
        if download and not path.exists():
            with urlopen(BASE+f'AzureLLMInferenceTrace_{tag}.csv',timeout=60) as src:
                data = src.read()
            if hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError(f'Unexpected Azure {tag} file')
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Unexpected digest for {path}')
        counts[tag] = Counter()
        with path.open(newline='') as stream:
            rows = csv.reader(stream)
            assert next(rows)==['TIMESTAMP','ContextTokens','GeneratedTokens']
            for ts,n,g in rows:
                assert re.fullmatch(r'2023-11-16 \d\d:\d\d:\d\d\.\d+',ts)
                assert n.isdecimal() and int(n)>0 and g.isdecimal()
                counts[tag][int(n)] += 1
    return [dict(tokens=t,code=counts['code'][t],conv=counts['conv'][t])
            for t in sorted(set(counts['code'])|set(counts['conv']))]


def run(args):
    width,area,t,bw,policy,cols = args
    ii = DESIGNS[width][1]
    return replay_linked((580,width,cols,area,t,bw,policy,ii))


def sweep(rows,jobs,bw,policy,sram=False):
    costs = profile()
    if sram:
        for w in DESIGNS:
            r = read(DEST.parent/f'sram/s{w}_estimate.csv')[0]
            assert int(r['width'])==w and float(r['period_ns'])<=5
            costs[f'link{w}']=round(float(r['area_um2'])*1000)
    ports = read(ROOT/'results/linked/ports.csv')
    tasks = []
    for w,(cols,ii) in DESIGNS.items():
        c,area = geometry(costs,w,580)
        assert c==({4:327,8:197}[w] if sram else cols) and ii==next(int(r['interval']) for r in ports
                                    if int(r['lanes'])==w and int(r['words_per_head'])==8)
        tasks.extend((w,area,r['tokens'],bw,policy,c) for r in rows)
    tasks.sort(key=lambda v:-v[2])
    results=[]
    with ProcessPoolExecutor(jobs) as pool:
        for i,r in enumerate(pool.map(run,tasks,chunksize=4),1):
            results.append(r)
            if i%500==0 or i==len(tasks):
                print(i,len(tasks),r['tokens'],flush=True)
    prefix='sram_' if sram else ''
    write(DEST/f'{prefix}linked_{bw}_{policy}.csv',results)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--jobs',type=int,choices=(1,2),default=2)
    cli.add_argument('--bw',type=int,choices=(128,512),default=512)
    cli.add_argument('--policy',type=int,choices=(0,1,2),default=0)
    cli.add_argument('--verify-only',action='store_true')
    cli.add_argument('--sram',action='store_true')
    args = cli.parse_args()
    rows = histogram(args.download)
    write(DEST/'lengths.csv',rows)
    print(len(rows), 'unique lengths',sum(r['code']+r['conv'] for r in rows),'requests',flush=True)
    if not args.verify_only:
        sweep(rows,args.jobs,args.bw,args.policy,args.sram)
