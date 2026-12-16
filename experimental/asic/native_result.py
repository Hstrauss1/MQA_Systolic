"""Write a human-readable result plus a compact artifact identifier for public CI."""
import csv
import json
import os
import re
import sys
from pathlib import Path
from native_inputs import CASES,FEEDBACK,ROOM,OUT,HERE
from equal_power import parse,SLACK

def summarize(name,path):
    assert name in CASES+FEEDBACK+ROOM
    log=path.read_text(errors='replace') if path.exists() else ''
    stages=re.findall(r'(?m)^ASIC_STAGE '+name+r' (\w+)',log)
    route=re.findall(r'ASIC_ROUTE (\d+) DRVS (\d+)',log)
    areas=re.findall(r'Design area ([0-9.]+) u\^2',log)
    errors=re.findall(r'(?m)^.*(?:\[ERROR |Error: |Killed|bad_alloc|Segmentation fault).*$',log)
    s=stages[-1] if stages else 'init'
    if route and route[-1]!=('1','0'):
        s='dirty'
    complete='ASIC_DONE '+name+' power' in log
    data=dict(design=name,stage=s,complete=int(complete),area_um2=areas[-1] if areas else '',
              drvs=route[-1][1] if route else '',routed=route[-1][0] if route else '',
              setup_ns='',hold_ns='',internal_w='',switching_w='',leakage_w='',total_w='',
              error=errors[-1][:220] if errors else '')
    warnings=re.findall(r'(\d+) unconstrained endpoints',log)
    data['unconstrained']=warnings[0] if warnings else ''
    timing=re.split(r'ASIC_EARLY_TIMING |ASIC_GLOBAL_TIMING|ASIC_EXTRACTED_TIMING',log)
    for section in reversed(timing[1:]):
        vals=[float(m[1]) for line in section.splitlines() if (m:=SLACK.match(line.strip()))]
        if len(vals)>=2:
            data.update(setup_ns=vals[0],hold_ns=vals[1])
            break
    if complete:
        try:
            power=parse(log,name)['routed_spef']
            for k in ('internal_w','switching_w','leakage_w','total_w'):
                data[k]=power[k]
        except (KeyError,ValueError) as err:
            data['error']=str(err)
            data['complete']=0
            data['stage']='parse'
    return data


def slug(row):
    # Public metadata lets a read-only client check completion and reproduce the
    # headline ratios without downloading the full, login-protected log.
    keys=('stage','complete','area_um2','routed','drvs','setup_ns','hold_ns',
          'internal_w','switching_w','leakage_w','total_w','unconstrained')
    return '_'.join(str(row[k]) if row[k]!='' else 'na' for k in keys)


if __name__=='__main__':
    name=sys.argv[1]
    path=OUT/(name+'-native.log')
    row=summarize(name,path)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/(name+'-native.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=row)
        w.writeheader()
        w.writerow(row)
    print(json.dumps(row,indent=2))
    if os.environ.get('GITHUB_OUTPUT'):
        if not row['complete'] and path.exists():
            tail=' '.join(path.read_text(errors='replace').strip().splitlines()[-6:])
            print('::warning title='+name+'::'+row['error']+' '+tail[:850])
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('tag='+slug(row),file=f)
            print('ok='+str(row['complete']),file=f)
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print('### '+name+'\n\n| Field | Value |\n|---|---:|',file=f)
            for k,v in row.items():
                print('|',k,'|',v,'|',file=f)
            print('\nAt 6 ns, 1.1 V and 10% assumed input activity. Use routed power only after extraction. '
                  'Inspect the log for hold, antenna and other violations.',file=f)
