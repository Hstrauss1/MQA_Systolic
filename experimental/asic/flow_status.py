"""Snapshot complete timing and power reports without assuming a VM is still running."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import re

from equal_power import BASE,SLACK,parse,save


def summarize(log):
    text=log.read_text(encoding='utf8',errors='replace')
    # The last line in a live log may still be under construction.
    text=text[:text.rfind('\n')+1]
    start=re.findall(r'(?m)^ASIC_START (\w+) (\w+) (\d+) (\w+)$',text)
    if not start:
        return None,[]
    if len(start)!=1:
        raise ValueError('Multiple runs in '+str(log))
    name,top,side,stop=start[0]
    complete=re.findall(r'(?m)^ASIC_STAGE '+name+r' (\w+)$',text)
    route=re.findall(r'(?m)^ASIC_ROUTE (\w+) DRVS (\d+)$',text)
    timing=[]
    capture=None
    slacks=[]
    for line in map(str.strip,text.splitlines()):
        if line.startswith('ASIC_EARLY_TIMING ') or line=='ASIC_EXTRACTED_TIMING':
            capture=line.split()[-1] if line.startswith('ASIC_EARLY_TIMING') else 'routed_spef'
            slacks=[]
        elif capture and (m:=SLACK.match(line)):
            slacks.append(float(m[1]))
            if len(slacks)==2:
                timing.append(dict(design=name,source=log.name,stage=capture,
                                   setup_slack_ns=slacks[0],hold_slack_ns=slacks[1],
                                   setup_ok=int(slacks[0]>=0),hold_ok=int(slacks[1]>=0)))
                capture=None
    reports=parse(text,name)
    for row in timing:
        row['input_10pct_w']=reports.get(row['stage'],{}).get('total_w')
    last=timing[-1] if timing else {}
    changed=datetime.fromtimestamp(log.stat().st_mtime,timezone.utc).isoformat(timespec='seconds')
    summary=dict(design=name,source=log.name,updated_utc=changed,top=top,core_side_um=side,
                 stop_requested=stop,last_completed_stage=complete[-1] if complete else '',
                 achieved_stop=int(f'ASIC_DONE {name} {stop}' in text),
                 route_flag=route[-1][0] if route else '',drvs=route[-1][1] if route else '',
                 last_timing_report=last.get('stage'),hold_ok=last.get('hold_ok'),
                 setup_ok=last.get('setup_ok'),last_power_report=next(reversed(reports),None),
                 watchdog_count=text.count('watchdog: BUG: soft lockup'),
                 final_log_line=text.strip().splitlines()[-1])
    return summary,timing


def main(base):
    statuses=[]
    timing=[]
    files=sorted([*base.glob('*-power.log'),*base.glob('*-power-direct.log')])
    for log in files:
        status,points=summarize(log)
        if status is None:
            print(log.name,'no completed run header')
            continue
        statuses.append(status)
        timing.extend(points)
        print(log.name,'completed:',status['last_completed_stage'] or 'none',
              'done:',status['achieved_stop'],'timing:',status['last_timing_report'],
              '10% reports:',status['last_power_report'])
    if statuses:
        save(base/'flow_status.csv',statuses)
    if timing:
        save(base/'flow_timing.csv',timing)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--directory',type=Path,default=BASE)
    main(cli.parse_args().directory)
