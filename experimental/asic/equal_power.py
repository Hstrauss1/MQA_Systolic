"""Compare full-design OpenROAD logs at the same activity and power cap.

Each stage gets its own budget, the smaller total at the 6 ns reference.
The MHz extrapolation holds leakage and switching activity per cycle fixed.
These are estimated frequency ceilings. Hold violations remain explicit.
"""
import argparse
import csv
import math
from pathlib import Path
import re

BASE=Path(__file__).resolve().parents[2]/'results/asic'
STAGES=['unplaced_no_wire','placed_ideal_clock','cts_before_repair','cts_placed','routed_spef']
NAMES=['linked','cached']
NUMBER=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
SLACK=re.compile(r'^worst slack(?:\s+(?:max|min|setup|hold))?\s+('+NUMBER+r')\s*$',re.I)
TOTAL=re.compile(r'^Total'+(r'\s+('+NUMBER+r')')*4+r'(?:\s+.*)?$')
GROUP=re.compile(r'^(Sequential|Combinational|Clock|Macro|Pad)'+
                 (r'\s+('+NUMBER+r')')*4+r'(?:\s+.*)?$')


def parse(text,name):
    identity='probe flow_probe 168' if name=='probe' else f'{name} {name}_array 840'
    if name.startswith('cg_'):
        from native_inputs import CG, DEST
        import json
        assert name in CG
        top=json.loads((DEST/f'{name}.json').read_bytes())['top']
        identity=f'{name} {top} 840'
    if name in ('carry0','carry2'):
        identity=f'{name} carry_loop 840'
    if name in ('score4','stripe4','lean4'):
        identity=f'{name} wave_array 840'
    if name in ('core1050_score4','core1050_stripe4','core1050_lean4','core1050_cached'):
        top='cached_array' if name=='core1050_cached' else 'wave_array'
        identity=f'{name} {top} 1050'
    if name.removeprefix('gated_') in ('rolling','paired','rolling2','paired2','direct','cluster','dual','overlap','fused','dual_fused','compact','dual16','compact_swap','compact_direct'):
        from map_arrays import TOPS
        identity=f"{name} {TOPS[name.removeprefix('gated_')][0]} 840"
    if not re.search(r'^ASIC_START '+identity+r' \w+',text,re.M):
        raise ValueError('Expected '+identity)
    if text.count('ASIC_START ')!=1:
        raise ValueError('Use one fresh log per case')
    rows={}
    stage=None
    capture=False
    slacks=[]
    complete=False
    groups={}
    for line in map(str.strip,text.splitlines()):
        if line.startswith('ASIC_ROUTE '):
            complete=line.split()[1:] in (['1','DRVS','0'],['true','DRVS','0'])
        if line.startswith('ASIC_EARLY_TIMING ') or line=='ASIC_EXTRACTED_TIMING':
            stage='routed_spef' if line=='ASIC_EXTRACTED_TIMING' else line.split()[1]
            if stage not in STAGES:
                raise ValueError(stage)
            slacks=[]
            capture=False
        elif line.startswith('ASIC_EARLY_POWER ') or line.startswith('ASIC_POWER '):
            _,which,activity=line.split()
            groups={}
            capture=float(activity)==0.1 and (which==stage or (
                which=='vectorless' and stage=='routed_spef' and complete))
            if capture and len(slacks)!=2:
                raise ValueError(f'{name}/{stage}: need setup then hold WNS, got {slacks}')
        elif stage and (match:=SLACK.match(line)):
            slacks.append(float(match[1]))
        elif capture and (match:=GROUP.match(line)):
            groups[match[1].lower()+'_w']=float(match[5])
        elif capture and (match:=TOTAL.match(line)):
            internal,switch,leak,total=map(float,match.groups())
            if not (min(internal,switch,leak)>=0 and total>leak and
                    math.isclose(internal+switch+leak,total,rel_tol=3e-5)):
                raise ValueError(f'inconsistent report_power totals: {line}')
            if stage in rows:
                raise ValueError('duplicate stage '+stage)
            # OpenSTA accumulates each group and the grand total separately
            # in single precision. Check the independent group sums to 0.05%
            # and expose the residual. The component check above is tighter.
            if groups and not math.isclose(sum(groups.values()),total,rel_tol=5e-4):
                raise ValueError(f'{name}/{stage} power groups disagree')
            rows[stage]=dict(stage=stage,design=name,period_ns=6.0,voltage_v=1.1,activity=0.1,
                             internal_w=internal,switching_w=switch,leakage_w=leak,total_w=total,
                             total_less_group_sum_w=total-sum(groups.values()) if groups else '',
                             setup_slack_ns=slacks[0],hold_slack_ns=slacks[1],**groups)
            capture=False
    return rows


def compare(linked,cached):
    rows=[]
    for stage in STAGES:
        if stage not in linked or stage not in cached:
            continue
        data=[linked[stage],cached[stage]]
        budget=min(r['total_w'] for r in data)
        pair_hold_ok=all(r['hold_slack_ns']>=0 for r in data)
        for r in data:
            p=r['period_ns']
            if p<=r['setup_slack_ns']:
                raise ValueError(f'WNS incompatible with single-cycle model at {stage}')
            setup=1000/(p-r['setup_slack_ns'])
            dynamic=r['total_w']-r['leakage_w']
            freq=1000/p*max(0,budget-r['leakage_w'])/dynamic
            model=min(freq,setup)
            hold_ok=r['hold_slack_ns']>=0
            rows.append(dict(**r,hold_ok=int(hold_ok),setup_mhz=setup,
                             budget_w=budget,power_mhz=freq,model_mhz=model,
                             hold_gated_mhz=model if hold_ok else '',
                             pair_hold_ok=int(pair_hold_ok),
                             reference_setup_ok=int(r['setup_slack_ns']>=0),
                             estimated_w_at_model_mhz=r['leakage_w']+dynamic*model*p/1000,
                             limiting_term='setup' if setup<freq else 'power',
                             leakage_exceeds_budget=int(budget<r['leakage_w'])))
    return rows


def save(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def self_test():
    mock='''ASIC_START CASE CASE_array 840 power
ASIC_EARLY_TIMING unplaced_no_wire
worst slack -2.0000
worst slack -0.02
ASIC_EARLY_POWER unplaced_no_wire 0.10
Total 3e-3 4e-3 1e-3 8e-3 100%
ASIC_ROUTE 1 DRVS 0
ASIC_EXTRACTED_TIMING
worst slack max 0.05
worst slack min 0.002
ASIC_POWER vectorless 0.05
Total 2e-3 2e-3 1e-3 5e-3 100%
ASIC_POWER vectorless 0.10
Total 4e-3 4e-3 1e-3 9e-3 100%
ASIC_POWER vectorless 0.20
Total 5e-3 6e-3 1e-3 12e-3 100%
'''
    a=parse(mock.replace('CASE','linked'),'linked')
    b=parse(mock.replace('CASE','cached').replace('4e-3 4e-3 1e-3 9e-3',
                                                 '8e-3 8e-3 1e-3 17e-3'),'cached')
    rows=compare(a,b)
    assert len(rows)==4 and rows[0]['model_mhz']==125 and not rows[1]['hold_gated_mhz']
    assert math.isclose(rows[3]['hold_gated_mhz'],1000/12) and rows[2]['pair_hold_ok']
    assert compare(a,{})==[]
    assert 'routed_spef' not in parse(mock.replace('CASE','linked').replace('DRVS 0','DRVS 1'),'linked')
    print('PASS: stage matching, setup, hold, budget, activity selection and route gate')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--directory',type=Path,default=BASE)
    cli.add_argument('--self-test',action='store_true')
    args=cli.parse_args()
    if args.self_test:
        self_test()
    else:
        base=args.directory
        parsed=[]
        for case in NAMES:
            data=parse((base/f'{case}-power.log').read_text(encoding='utf8',errors='replace'),case)
            print(case,'complete power reports',list(data))
            parsed.append(data)
        rows=compare(*parsed)
        if not rows:
            raise SystemExit('No common complete stage. No estimates written.')
        save(base/'equal_power.csv',rows)
        for stage in STAGES:
            group=[r for r in rows if r['stage']==stage]
            if group:
                save(base/f'equal_power_{stage}.csv',group)
                for r in group:
                    print(stage,r['design'],'budget W',r['budget_w'],'model MHz',r['model_mhz'],
                          'hold gated MHz',r['hold_gated_mhz'] or 'unavailable')
