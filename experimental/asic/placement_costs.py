"""Extract the first legalized placement from every comparable log.

Leave fields blank if a subsequent timing or power report is incomplete.
"""
import csv
import json
import re

from equal_power import BASE,save,parse
from flow_status import summarize
from route_report import LOGS


def extract(name,path):
    raw=path.read_text(errors='replace')
    raw=raw[:raw.rfind('\n')+1]
    m=re.search(r'ASIC_START (\w+) (\w+) (\d+) power',raw)
    if not m:
        return
    assert name==m[1] and m[3]=='840'
    run=raw.split('ASIC_EARLY_TIMING placed_ideal_clock',1)[0]
    first=re.search(r'Placement Analysis.*?Design area ([\d.]+) u\^2 (\d+)% utilization',run,re.S)
    if not first:
        return
    def grab(pattern):
        return re.search(pattern,run)[1]
    if name.startswith('gated_'):
        with (BASE/'gated_activity_summary.csv').open() as f:
            area=next(float(r['area_um2']) for r in csv.DictReader(f)
                      if r['design']==name.removeprefix('gated_'))
    else:
        area=json.loads((BASE/f'{name}_map.json').read_text())['area_um2']
    a=float(first[1])
    assert abs(a/(840**2)*100-int(first[2]))<=1
    _,observations=summarize(path)
    post=next((r for r in observations if r['stage']=='placed_ideal_clock'),{})
    power=parse(raw,name).get('placed_ideal_clock',{})
    return dict(design=name,source=path.name,core_side_um=840,mapped_um2=area,
        placed_um2=a,reported_utilization_pct=first[2],area_growth_pct=(a/area-1)*100,
        overflow=grab(r'Finished with Overflow:\s*([\d.]+)'),
        buffers=grab(r'Inserted (\d+) buffers in'),resized=grab(r'Resized (\d+) instances'),
        legalized_hpwl_um=grab(r'legalized HPWL\s+([\d.]+) u'),
        setup_slack_ns=post.get('setup_slack_ns'),hold_slack_ns=post.get('hold_slack_ns'),
        input_10pct_w=power.get('total_w'))


if __name__=='__main__':
    targets={**LOGS,**{n:n+'-power-match.log' for n in ('gated_rolling','gated_direct')}}
    rows=[r for n,path in targets.items() if (BASE/path).exists() and (r:=extract(n,BASE/path))]
    for r in rows:
        print(r['design'],r['placed_um2'],'um2','growth %.2f%%'%r['area_growth_pct'],
              r['setup_slack_ns'],r['hold_slack_ns'],r['input_10pct_w'])
    if rows:
        save(BASE/'placement_costs.csv',rows)
