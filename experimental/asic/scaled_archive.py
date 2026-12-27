"""Verify complete activity coverage on fresh, routed scaled layouts."""
import argparse
import json
import os
from pathlib import Path
import re

BASE=Path('results/asic')


def report(top):
    folder=BASE/'runs'/top
    row=json.loads((folder/'settled.json').read_text())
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
    parser.add_argument('top',choices=('kvphy','kvbase'))
    report(parser.parse_args().top)
