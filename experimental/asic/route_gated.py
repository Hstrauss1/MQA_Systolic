"""Run matched gated jobs sequentially. Native OpenROAD or a local guest launcher."""
import argparse
import csv
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from flow_status import summarize
from equal_power import compare,parse,save,BASE

ROOT=BASE.parents[1]
NAMES=('gated_rolling','gated_direct')


def log(name):
    return BASE/(name+'-power-match.log')


def check(name):
    path=BASE/(name+'.v')
    net=path.read_bytes()
    with (BASE/'gated_banks.csv').open() as f:
        hashes=[r['gated_sha256'] for r in csv.DictReader(f) if 'gated_'+r['design']==name]
    assert len(hashes)==56 and set(hashes)=={hashlib.sha256(net).hexdigest()}
    assert net.count(b'CLKGATE_X1 mqa_gate_icg')==28


def status(states):
    summary=[]
    reports=[]
    for name in NAMES:
        path=log(name)
        s=None
        power={}
        if path.exists():
            text=path.read_text(errors='replace')
            s,_=summarize(path)
            if s:
                power=parse(text[:text.rfind('\n')+1],name)
        reports.append(power)
        summary.append(dict(design=name,state=states[name],
                            last_completed_stage=s['last_completed_stage'] if s else '',
                            achieved_stop=s['achieved_stop'] if s else '',
                            route_flag=s['route_flag'] if s else '',
                            drvs=s['drvs'] if s else '',
                            last_timing_report=s['last_timing_report'] if s else '',
                            setup_ok=s['setup_ok'] if s else '',hold_ok=s['hold_ok'] if s else '',
                            log=path.name))
    save(BASE/'gated_physical_status.csv',summary)
    if all(reports):
        overlap=compare(*reports)
        if overlap:
            save(BASE/'gated_physical_power.csv',overlap)


def win_free():
    data=(ctypes.c_ulonglong*8)()
    data[0]=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(data):
        raise OSError('Cannot verify memory headroom')
    return min(data[2],data[4])//(1024**2)


def main(guest,threads):
    states={name:'queued' for name in NAMES}
    for name in NAMES:
        check(name)
        if log(name).exists():
            raise FileExistsError('Preserve prior run at '+str(log(name)))
    status(states)
    for name in NAMES:
        if guest:
            # Avoid compounding pressure from concurrent, already running EDA tasks.
            deadline=time.monotonic()+8*3600
            while win_free()<5888:
                states[name]='waiting for physical and commit memory'
                status(states)
                if time.monotonic()>=deadline:
                    states[name]='memory wait expired'
                    break
                time.sleep(60)
            if states[name]=='memory wait expired':
                states.update({n:'insufficient memory' for n in states if states[n]=='queued'})
                status(states)
                return 1
            cmd=[sys.executable,'-B',str(guest),name,'power','3584','match']
            proc=subprocess.Popen(cmd,cwd=guest.parent)
        else:
            env=dict(os.environ,ASIC_CASE=name,ASIC_STOP='power',ASIC_SKIP_EARLY_POWER='1')
            env.pop('ASIC_VCD',None)
            cmd=['openroad','-threads',str(threads),'-no_init','-no_splash','-exit',
                 'experimental/asic/flow.tcl']
            with log(name).open('xb') as f:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        states[name]='running'
        while proc.poll() is None:
            status(states)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
        done=log(name).exists() and f'ASIC_DONE {name} power' in log(name).read_text(errors='replace')
        states[name]='completed' if done and proc.returncode==0 else f'incomplete exit {proc.returncode}'
        status(states)
    return int(any(s!='completed' for s in states.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows-guest',type=Path)
    p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    sys.exit(main(args.windows_guest.resolve() if args.windows_guest else None,args.threads))
