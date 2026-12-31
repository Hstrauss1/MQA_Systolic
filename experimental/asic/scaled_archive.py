"""Verify complete activity coverage on fresh, routed scaled layouts."""
import argparse
import json
import os
from pathlib import Path
import re
from kv_map import TOPS, FAST_TOPS

BASE=Path('results/asic')


def report(top,label='settled'):
    folder=BASE/'runs'/top
    prefix='' if label=='settled' else label+'-'
    row=json.loads((folder/(label+'.json')).read_text())
    assert row['top']==top and row.get('mode','causal')==('causal' if not prefix else label)
    row.update(run=int(os.environ['GITHUB_RUN_ID']),sha=os.environ['GITHUB_SHA'])
    for view in ('standard','sensitivity'):
        log=(folder/(prefix+view+'.log')).read_text(errors='replace')
        power,=re.findall(r'(?m)^PAGE_POWER (.+)$',log)
        count,lost,*values=power.split()
        assert int(count)==row['pins'] and int(lost)==0,(count,lost,row['pins'])
        row[view]=list(map(float,values))
        assert abs(sum(row[view][:3])/row[view][3]-1)<.001
        row[view+'_macro_w']=float(re.search(r'(?m)^PAGE_MACRO (.+)$',log)[1].split()[-1])
    print('::notice title='+prefix+'Settled pins::'+json.dumps(row,separators=(',',':')))
    (folder/(prefix+'switching.json')).write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('top',choices=TOPS)
    top=parser.parse_args().top
    report(top)
    if top in FAST_TOPS:
        for mode in ('dense','decode'):
            report(top,mode)
