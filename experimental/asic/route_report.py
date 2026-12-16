"""Collect same-stage OpenROAD evidence without treating a live log as closure."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
from pathlib import Path
import re
import time

import flow_status
import equal_power

BASE=equal_power.BASE
LOGS={'linked':'linked-power.log','cached':'cached-power.log','banked':'banked-power-direct.log'}


def milestone(text):
    if 'EDA_STATUS ' in text:
        code=re.findall(r'EDA_STATUS (\d+)',text)
        if code:
            return 'guest exited '+code[-1]
    if '[ERROR ' in text:
        return 'error in log'
    solved=re.findall(r'Finished with Overflow:\s*([\d.]+)',text)
    if solved and 'ASIC_EARLY_TIMING placed_ideal_clock' not in text:
        return 'global placement converged at overflow '+solved[-1]
    iters=re.findall(r'\[NesterovSolve\]\s*Iter:\s*(\d+)\s+overflow:\s*([\d.]+)',text)
    if iters and not re.search(r'ASIC_(?:EARLY_TIMING placed|STAGE \w+ place)',text):
        n,f=iters[-1]
        return f'last placement iteration {n}, overflow {f}'
    return 'see log'


def snapshot(base):
    with redirect_stdout(io.StringIO()):
        flow_status.main(base)
        equal_power_main(base)
    lines=['# Local emulator snapshot','',
           'For the corrected Linux runs see [native results](../../experimental/native-results.md). '
           'This earlier local experiment used the original alias handling.','',
           'Snapshot at '+datetime.now(timezone.utc).isoformat(timespec='seconds')+'.',
           'This table records completed stages. A log can remain after a process stops. '
           'The linked and cached jobs use identical 840 µm square cores and a 6 ns target. '
           'The additional banked run omits early power reporting.','',
           '| Design | Last complete | Route flag | DRC count | Latest timing | Setup ns | Hold ns | Observation |',
           '|---|---|---:|---:|---|---:|---:|---|']
    finished=True
    for name,filename in LOGS.items():
        path=base/filename
        if not path.exists():
            finished=False
            continue
        s,measurements=flow_status.summarize(path)
        if not s:
            finished=False
            continue
        text=path.read_text(errors='replace')
        finished &= bool(s['achieved_stop'] or re.search(r'EDA_STATUS \d+',text))
        last=measurements[-1] if measurements else {}
        lines.append(f"| [{name}]({filename}) | {s['last_completed_stage']} | {s['route_flag']} | "
                     f"{s['drvs']} | {s['last_timing_report']} | {last.get('setup_slack_ns','')} | "
                     f"{last.get('hold_slack_ns','')} | {milestone(text)} |")
    lines.extend(['','## Matched power estimates','',
                  'OpenSTA propagates 10% input activity. Values differ from workload replay. '
                  'The budget is the lower total power at each shared stage. '
                  'The projections scale dynamic power with frequency at fixed voltage. '
                  'A frequency change cannot fix failed hold checks.',''])
    rows=common(base)
    for stage in equal_power.STAGES:
        pair=[r for r in rows if r['stage']==stage]
        if not pair:
            continue
        a,b=pair
        lines.append(f"- **{stage}** at {1000*a['budget_w']:.3f} mW gives "
                     f"{a['model_mhz']:.2f} MHz linked and {b['model_mhz']:.2f} MHz cached. "
                     +('Both reported hold slacks are nonnegative.' if a['pair_hold_ok']
                        else 'At least one design fails hold.'))
    lines+=['']
    statuses=[flow_status.summarize(base/LOGS[n])[0] for n in ('linked','cached')
              if (base/LOGS[n]).exists()]
    clean=(len(statuses)==2 and all(s and s['route_flag']=='1' and s['drvs']=='0'
           and s['achieved_stop'] and s['last_timing_report']=='routed_spef'
           and s['setup_ok'] and s['hold_ok'] for s in statuses))
    if clean and any(r['stage']=='routed_spef' for r in rows):
        lines+=['Both primary jobs report routed designs, zero signal routing violations '
                'and nonnegative extracted setup and hold slack. See the logs for antenna, '
                'slew, fanout, capacitance and other checks. This is an exploratory flow.']
    else:
        lines+=['**No matched routed result with clean setup and hold is established.**']
    lines+=['','[All timing reports](flow_timing.csv) · [Shared power reports](equal_power.csv) · '
            '[Workload activity estimates](activity_summary.csv)','']
    tmp=base/'physical-status.md.tmp'
    tmp.write_text('\n'.join(lines),encoding='utf8')
    tmp.replace(base/'physical-status.md')
    return finished


def common(base):
    parsed=[]
    for name in ('linked','cached'):
        path=base/LOGS[name]
        if not path.exists():
            return []
        text=path.read_text(errors='replace')
        parsed.append(equal_power.parse(text[:text.rfind('\n')+1],name))
    return equal_power.compare(*parsed)


def equal_power_main(base):
    rows=common(base)
    if rows:
        equal_power.save(base/'equal_power.csv',rows)
        for stage in equal_power.STAGES:
            pair=[r for r in rows if r['stage']==stage]
            if pair:
                equal_power.save(base/('equal_power_'+stage+'.csv'),pair)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=BASE)
    p.add_argument('--watch-minutes',type=int,default=0)
    args=p.parse_args()
    end=time.monotonic()+60*args.watch_minutes
    last=None
    while True:
        sig=[(path.name,path.stat().st_size) for path in args.directory.glob('*-power*.log')]
        if sig!=last:
            done=snapshot(args.directory)
            last=sig
            if done:
                break
        if time.monotonic()>=end:
            break
        time.sleep(60)
    print(args.directory/'physical-status.md')
