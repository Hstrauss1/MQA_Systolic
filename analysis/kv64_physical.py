"""Read the public check annotations and pair the two scaled OpenROAD runs."""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen

OUT=Path(__file__).resolve().parents[1]/'results'/'kv_stationary'
API='https://api.github.com/repos/Hstrauss1/MQA_Systolic/'
TOPS=('kvphy','kvbase')
PROFILES=('ports','0.05','0.10','0.20')


def get(route):
    req=Request(API+route,headers={'Accept':'application/vnd.github+json',
                                   'User-Agent':'MQA-Systolic-public-results'})
    with urlopen(req,timeout=45) as f:
        return json.load(f)


def fetch(run,top):
    result=get(f'actions/runs/{run}')
    assert result['path']=='.github/workflows/kv-route.yml'
    jobs=get(f'actions/runs/{run}/jobs?per_page=30')['jobs']
    job,=[j for j in jobs if j['name']=='route']
    annotations=get(f"check-runs/{job['id']}/annotations?per_page=100")
    for a in annotations:
        print(run,a['title'],a['message'][:700])
    assert result['conclusion']==job['conclusion']=='success',(run,result['conclusion'])
    row,=[json.loads(a['message']) for a in annotations if a['title']=='KV extracted']
    assert row['top']==top
    gate=[json.loads(a['message']) for a in annotations if a['title']=='Settled pins']
    if gate:
        detail,=gate
        assert detail['top']==top and detail['cycles']==row['cycles']
        row['layout_run']=detail['run']
        row['layout_commit']=detail['sha']
        row['gates']=detail
        row['settled']=detail['standard']
        row['sram_sensitivity']=detail['sensitivity']
    row.update(commit=result['head_sha'],url=result['html_url'],job=job['id'])
    return row


def verify(rows):
    a,b=rows
    assert a['commit']==b['commit']
    assert 'gates' in a and 'gates' in b, 'Both routed gate replays are required'
    assert a['layout_commit']==b['layout_commit']
    assert a['layout_commit']!='20936a2d2195fcae7d3ff4816a3ad45afd2f6111', 'Invalid address routing'
    assert a['period_ns']==b['period_ns']==12
    inputs=[]
    for row,top in zip(rows,TOPS):
        assert row['top']==top and row['drvs']==0 and row['area_um2']>0
        with (OUT/f'{top}.csv').open() as f:
            trace=next(csv.DictReader(f))
        assert trace['case']=='random' and trace['causal']=='1' and trace['decode']=='0'
        assert row['cycles']==int(trace['cycles'])
        if 'gates' in row:
            assert row['gates']['state_sha256']==trace['state_sha256']
            assert row['gates']['banks']==row['sram_banks']
        inputs.append(trace['input_sha256'])
        for key in profiles(row):
            i,s,l,p=row[key]
            assert min(i,s,l)>0 and abs((i+s+l)/p-1)<.001
    assert inputs[0]==inputs[1]


def profiles(row):
    return ('settled','sram_sensitivity',*PROFILES) if 'gates' in row else PROFILES


def point(row,profile,target_mw):
    # Constant voltage, constant switching per cycle, fixed leakage.
    # No operation above the specified design clock or with failing hold.
    period=row['period_ns']
    cycles=row['cycles']
    _,_,leak,total=[1000*x for x in row[profile]]
    dynamic=total-leak
    ratio=min(1.,(target_mw-leak)/dynamic)
    good=min(row['setup_ns'],row['hold_ns'])>=0
    feasible=good and ratio>0
    power=leak+dynamic*ratio if feasible else None
    return dict(top=row['top'],activity=profile,target_mw=target_mw,cycles=cycles,
                core_um2=1440**2,design_um2=row['area_um2'],macros=row['sram_banks'],
                setup_ns=row['setup_ns'],hold_ns=row['hold_ns'],timing_ok=int(good),
                design_mhz=1000/period,design_mw=total,leakage_mw=leak,
                design_leakage_fraction=leak/total,design_pj_per_cycle=total*period,
                design_nj_per_job=total*period*cycles/1000,
                capped_mhz=1000*ratio/period if feasible else None,
                capped_mw=power,capped_leakage_fraction=leak/power if feasible else None,
                capped_us_per_job=period*cycles/(1000*ratio) if feasible else None,
                capped_nj_per_job=power*period*cycles/(1000*ratio) if feasible else None)


def evaluate(rows):
    verify(rows)
    cases=[]
    for k in profiles(rows[0]):
        shared=min(1000*r[k][3] for r in rows)
        for label,target in (('15mW',15.),('equal_power',shared)):
            a,b=[point(r,k,target) for r in rows]
            speed=None
            if a['capped_mhz'] and b['capped_mhz']:
                speed=b['capped_us_per_job']/a['capped_us_per_job']
            for r in (a,b):
                r.update(comparison=label,kv_over_tiled_throughput=speed,
                         kv_over_tiled_throughput_per_design_area=(
                             speed*b['design_um2']/a['design_um2'] if speed else None))
                cases.append(r)
            if k==profiles(rows[0])[0]:
                print(a,b)
    return cases


def thresholds(cases):
    """Vary one cost at a time at the 15 mW operating point."""
    for i in (0,4):
        a,b,eq,_=cases[i:i+4]
        assert a['activity'] in ('settled','sram_sensitivity')
        assert b['leakage_mw']<a['leakage_mw']<15<a['design_mw']<b['design_mw']
        tie_mhz=b['capped_mhz']*a['cycles']/b['cycles']
        dynamic=a['design_mw']-a['leakage_mw']
        max_leak=15-dynamic*tie_mhz/a['design_mhz']
        yield dict(profile=a['activity'],tie_cycles=a['cycles']*a['kv_over_tiled_throughput'],
                   tie_mhz=tie_mhz,leakage_ceiling_mw=max_leak,
                   leakage_reduction=1-max_leak/a['leakage_mw'],
                   dynamic_pj=dynamic*1000/a['design_mhz'],
                   dynamic_ceiling_pj=(15-a['leakage_mw'])*1000/tie_mhz,
                   peak_ratio=eq['kv_over_tiled_throughput'],peak_mw=eq['target_mw'])


def report(rows,cases):
    """Generate evidence directly from the archived timing/power records."""
    titles={'kvphy':'Array','kvbase':'Tiled'}
    activity={'ports':'Primary inputs only','settled':'Settled pin replay',
              'sram_sensitivity':'SRAM sensitivity','0.05':'5% assumed','0.10':'10% assumed',
              '0.20':'20% assumed'}
    doc=['# Extracted timing and power for the two scaled engines','',
         'Each job covers one four-token causal prefill with two heads. The output divider is external. '
         'Both use a 1,440 µm square core, the same 0.43 placement density target, 12 ns clock, '
         'metal 2–10 routing limits, timing repair, SRAM views and extraction settings. '
         'The common core allocation is 2.0736 mm². The design areas below are the occupied '
         'areas reported by OpenROAD. No padding or fractional replication equalizes cell area.','',
         '| Engine | Area (µm²) | Setup slack (ns) | Hold slack (ns) | Routing violations | Clocks |',
         '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        doc.append(f"| [{titles[r['top']]}]({r['url']}) | {r['area_um2']:,.0f} | {r['setup_ns']:.4f} | "
                   f"{r['hold_ns']:.4f} | {r['drvs']} | {r['cycles']} |")
    doc.extend(['',f"At the same clock, the array delivers **{rows[1]['cycles']/rows[0]['cycles']:.4f}×** "
                f"the tiled throughput and uses **{rows[0]['area_um2']/rows[1]['area_um2']-1:.2%}** more reported area.",
                '', '## Power and latency at a 15 mW engine limit','',
                'The design clock is 83.33 MHz. Energy and latency refer to the full job. '
                'The capped estimate holds voltage, activity per clock and leakage constant and scales only '
                'dynamic power with frequency. The cap excludes external memory and the rest of the system. '
                'A dash means the timing or leakage constraints leave no feasible estimate.','',
                '| Activity | Engine | Design mW | Design nJ | Leakage mW | Capped leakage | Capped MHz | Capped µs | Capped nJ |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    def show(n,spec='.2f'):
        return format(n,spec) if n is not None else '—'
    for r in cases:
        if r['comparison']!='15mW':
            continue
        doc.append(f"| {activity[r['activity']]} | {titles[r['top']]} | {r['design_mw']:.3f} | "
                   f"{r['design_nj_per_job']:.2f} | {r['leakage_mw']:.3f} | {show(r['capped_leakage_fraction'],'.1%')} | "
                   f"{show(r['capped_mhz'])} | {show(r['capped_us_per_job'])} | {show(r['capped_nj_per_job'])} |")
    doc.extend(['','## Array throughput divided by tiled throughput','',
                'Above one favors the array. Equal power uses the lower of the two uncapped powers at the design clock. '
                'The last column divides throughput by occupied design area before taking the ratio.','',
                '| Activity | At 15 mW | Equal power (mW) | At equal power | Per occupied area at 15 mW |',
                '|---|---:|---:|---:|---:|'])
    for i in range(0,len(cases),4):
        x,y=cases[i],cases[i+2]
        doc.append(f"| {activity[x['activity']]} | {show(x['kv_over_tiled_throughput'],'.4f')} | "
                   f"{y['target_mw']:.3f} | {show(y['kv_over_tiled_throughput'],'.4f')} | "
                   f"{show(x['kv_over_tiled_throughput_per_design_area'],'.4f')} |")
    if 'gates' in rows[0]:
        std,alternate=thresholds(cases)
        doc.extend(['','## What would close the gap?','',
                    f"At 15 mW the array must finish within **{std['tie_cycles']:.2f} clocks** "
                    f"at its projected clock, or reach **{std['tie_mhz']:.2f} MHz** at 862 clocks. "
                    f"The corresponding SRAM sensitivity is {alternate['tie_cycles']:.2f} clocks. "
                    "These are one-variable targets. A new schedule would need a new activity measurement.",'',
                    f"If leakage stays fixed, dynamic energy has to fall from {std['dynamic_pj']:.2f} "
                    f"to {std['dynamic_ceiling_pj']:.2f} pJ per clock. With dynamic energy fixed, "
                    f"leakage must fall to {std['leakage_ceiling_mw']:.3f} mW "
                    f"({std['leakage_reduction']:.1%} lower).",'',
                    "Changing only the common budget cannot produce a crossover under these assumptions. "
                    "The array has higher leakage, so the frequency ratio increases with budget while "
                    "both engines are power-limited. Once the array reaches its frequency ceiling, the "
                    "tiled engine continues to speed up. The highest array-to-tiled throughput ratio "
                    f"is {std['peak_ratio']:.4f} at {std['peak_mw']:.3f} mW.",'',
                    "The assumed input-activity sweeps produce unusually high array power and a very "
                    "different ranking magnitude. They are diagnostic only. Use settled replay and "
                    "the SRAM sensitivity for conclusions."])
        doc.extend(['','## Coverage and limitations','',
                    'The settled replay checks the complete state digest for each routed netlist against its own RTL. '
                    'It models one transition between successive settled samples and clock pulses on the clock tree. '
                    'The standard memory view can underrepresent output switching. The sensitivity run adds a '
                    'power-only arc from SRAM enable to data so output activity reaches downstream logic. '
                    'Timing always uses the unmodified library. Neither view accounts for all glitches or establishes silicon power.',''])
        for r in rows:
            g=r['gates']
            doc.append(f"- [{titles[r['top']]} layout](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/{g['run']}) "
                       f"with {g['pins']:,} annotated pins, {g['reads']:,} RAM reads and {g['writes']:,} writes.")
    doc.extend(['','[Raw annotation records](physical.json) · [Full precision results](physical.csv) · '
                '[Physical workflow](../../.github/workflows/kv-route.yml) · [Rebuild](../../analysis/kv64_physical.py)',''])
    (OUT/'physical.md').write_text('\n'.join(doc),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',type=int,nargs=2,metavar=('KV_RUN','TILED_RUN'))
    args=parser.parse_args()
    evidence=OUT/'physical.json'
    if args.fetch:
        rows=[fetch(run,top) for run,top in zip(args.fetch,TOPS)]
        verify(rows)
        evidence.write_text(json.dumps(rows,indent=2)+'\n')
    rows=json.loads(evidence.read_text())
    cases=evaluate(rows)
    report(rows,cases)
    with (OUT/'physical.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cases[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(cases)
