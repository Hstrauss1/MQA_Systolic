"""Reconcile the pinned OpenSTA unconstrained endpoint counts against direct constants."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'results/asic'
STA_REV='aa598a2f14c5c142e90391a69988523505e7db3d'


def need(ok,label):
    if not ok:
        raise ValueError(label)


def audit(case,native=None):
    gated=case.startswith('gated_')
    suffix='-power-direct.log' if case=='banked' else '-power.log'
    if gated:
        suffix='-power-match.log'
    if native is None:
        log=(BASE/(case+suffix)).read_text(encoding='utf8',errors='replace')
    src=BASE/f'{case}.v'
    if case in ('score4','stripe4','lean4') and native is not None:
        src=BASE/f'{case}-pins.v'
        with (BASE.parent/f'stationary/{case}_graph.csv').open() as f:
            [mapped]=csv.DictReader(f)
        need(mapped['mapped_graph']==mapped['reimported_graph'],'physical wiring mismatch')
        native['netlist']=mapped['physical_sha256']
    v=src.read_text(encoding='utf8')
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if native is not None and native.get('netlist'):
        need(native['netlist']==digest,'mapped gate hash mismatch')
    elif gated:
        with (BASE/'gated_banks.csv').open() as f:
            hashes={r['gated_sha256'] for r in csv.DictReader(f) if 'gated_'+r['design']==case}
        need(hashes=={digest},'gated netlist digest differs')
    else:
        manifest=json.loads((BASE/f'{case}_map.json').read_text())
        need(digest==manifest['netlist'],'netlist digest differs')
    if native is None:
        need('ga008522d8' in log and log.count('ASIC_START ')==1,'expected one pinned OpenROAD run')
        warnings=re.findall(r'There are (\d+) unconstrained endpoints',log)
        need(len(warnings)==1,'expected a single check_setup report')
        reported=int(warnings[0])
        counts=re.search(r'ASIC_INSTANCES (\d+) BANKS (\d+)',log)
        banks=int(counts[2])
    else:
        banks=v.count('  fakeram45_32x64 ')
        reported=native.get('reported')
    lib=(BASE/'platform/lib/fakeram45_32x64.lib').read_text()
    mask_desc=lib.split('bus(w_mask_in)',1)[1]
    need('setup_rising' in mask_desc and 'related_pin' in mask_desc,'RAM mask missing setup arc')
    sdc=(HERE/'constraints.sdc').read_text()
    need('[all_outputs]' in sdc and 'set_max_delay' not in sdc and 'set_false_path' not in sdc,
         'unexpected constraint exceptions')
    ties=re.findall(r'(?m)^  LOGIC([01])_X1 (\S+)\s*\(\s*\.Z\(([^)]+)\)\s*\);',v)
    high={net:inst for val,inst,net in ties if val=='1'}
    low={net:inst for val,inst,net in ties if val=='0'}
    need(len(ties)==len(high)+len(low),'non-unique driver')
    need(len(high)==64*banks,'tie-high count')
    expected_low={f'out_index[{i}]' for i in range(5,16)} if case=='cached' else set()
    if case in ('carry0','carry2'):
        expected_low={f'out_index[{i}]' for i in range(4,16)}
    if case=='rolling2':
        expected_low={f'out_index[{i}]' for i in range(4,16)}|{f'q_index[{i}]' for i in range(5,16)}
    if gated:
        first=4 if case in ('gated_dual16','gated_compact','gated_compact_swap','gated_compact_direct') else 3
        ports=('out_index',) if case=='gated_fused' else ('out_index','q_index')
        expected_low={f'{p}[{i}]' for p in ports for i in range(first,16)}
        need(re.search(r'(?m)^  output \[15:0\] q_index;',v),'missing q_index')
    need(set(low)==expected_low,'unexpected tie-low connection')
    if low:
        need(re.search(r'(?m)^  output \[15:0\] out_index;',v),'missing out_index')
    occurrences=Counter(re.findall(r'\b_\d+_\b',v))
    declarations=set(re.findall(r'(?m)^  wire (_\d+_);',v))
    rows=[]
    seen=set()
    clocks=set()
    for bank,connections in re.findall(r'(?ms)^  fakeram45_32x64 (\S+)\s+\((.*?)\);',v):
        if gated:
            ck=re.search(r'\.clk\((mqa_gate_ck\d+)\)',connections)
            need(ck and ck[1] not in clocks,'missing or shared clock gate')
            clocks.add(ck[1])
        else:
            need('.clk(clk)' in connections,'RAM off primary clock')
        mask=re.search(r'\.w_mask_in\(\{([^}]+)\}\)',connections)
        nets=[x.strip() for x in mask[1].split(',')]
        need(len(nets)==64,'mask width')
        for bit,net in enumerate(reversed(nets)):
            # Every such net occurs exactly three times, as declaration, driver
            # and this one load. There are no extra loads or alias assignments.
            need(net in high and net not in seen and net in declarations and
                 occurrences[net]==3,'unexpected mask wiring '+net)
            seen.add(net)
            rows.append(dict(design=case,endpoint=bank.lstrip('\\')+f'/w_mask_in[{bit}]',
                             value=1,tie_cell=high[net],net=net))
    need(seen==set(high),'unmatched tie-high driver')
    for net,inst in low.items():
        rows.append(dict(design=case,endpoint=net,value=0,tie_cell=inst,net=net))
    need(len({r['endpoint'] for r in rows})==len(rows),'repeated endpoint')
    if native is None:
        need(len(rows)==reported,'warning count mismatch')
    dffs=len(re.findall(r'(?m)^  DFF_X\d+ ',v))
    if gated:
        need(len(clocks)==banks==v.count('CLKGATE_X1 mqa_gate_icg'),'wrong gate count')
        need(set(re.findall(r'\.GCK\((mqa_gate_ck\d+)\)',v))==clocks,'gate output mismatch')
    need(dffs+len(clocks)==v.count('.CK(clk)')>0,'DFF off primary clock')
    summary=dict(design=case,opensta_revision=STA_REV,netlist_sha256=digest,
                 reported_unconstrained=reported,mask_bit_ties=len(high),
                 output_ties=len(low),unexplained=None if reported is None else reported-len(rows),
                 direct_clock_dffs=dffs,direct_clock_macros=banks-len(clocks),gated_macros=len(clocks))
    if native is not None:
        from physical_netlist import strip_dead_aliases
        physical,unused=strip_dead_aliases(v)
        summary.update(removed_unused_assignments=unused,
                       physical_sha256=hashlib.sha256(physical.encode()).hexdigest())
    print(summary)
    return summary,rows


def clocked_summary(name,reported):
    # clocked_physical checks each reimported mask load, clock fanout, CE
    # and constant output. Require this exact graph and structural input.
    from native_inputs import DEST,CG
    need(name in CG,'unrecognized clocked tile')
    meta=json.loads((DEST/f'{name}.json').read_bytes())
    digest=hashlib.sha256((BASE/f'{name}-physical.v').read_bytes()).hexdigest()
    need(digest==meta['sha256'] and meta['replicated_graph']==meta['reimported_graph'],
         'clocked implementation changed')
    masks=meta['mask_bit_ties']
    outputs=meta['output_ties']
    return dict(design=name,opensta_revision=STA_REV,netlist_sha256=digest,
                reported_unconstrained=reported,mask_bit_ties=masks,output_ties=outputs,
                unexplained=None if reported is None else reported-masks-outputs,
                direct_clock_dffs=meta['direct_clock_dffs'],direct_clock_macros=0,
                gated_macros=meta['macros'],removed_unused_assignments=0,physical_sha256=digest)


def native_table():
    from native_inputs import CASES,FEEDBACK,ROOM,CG
    import sys
    sys.path.insert(0,str(HERE.parents[1]/'analysis'))
    from cluster_comparison import collect
    energy,physical=collect()
    rows=[]
    for name in CASES+FEEDBACK:
        if name.startswith('gated_h4_'):
            continue
        netlist=energy.get(name,{}).get('netlist')
        count=physical.get(name,{}).get('unconstrained')
        reported=int(count) if count and count!='na' else None
        if name in CG:
            rows.append(clocked_summary(name,reported))
            continue
        summary,_=audit(name,dict(netlist=netlist,reported=reported))
        rows.append(summary)
        wide='core1050_'+name
        if wide in ROOM:
            # The two floorplans use byte-identical structural inputs.
            need(hashlib.sha256((BASE/(wide+'-physical.v')).read_bytes()).hexdigest()
                 ==summary['physical_sha256'],'floorplans use different physical netlists')
            n=physical.get(wide,{}).get('unconstrained')
            extras=int(n)-summary['mask_bit_ties']-summary['output_ties'] if n else None
            rows.append(dict(summary,design=wide,reported_unconstrained=n,unexplained=extras))
    with (BASE.parent/'cluster/native_endpoints.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--native']:
        native_table()
        sys.exit(0)
    cases=['linked','cached']
    direct=BASE/'banked-power-direct.log'
    if direct.exists() and 'ASIC_EARLY_TIMING' in direct.read_text(encoding='utf8',errors='replace'):
        cases.append('banked')
    for case in ('gated_rolling','gated_direct'):
        path=BASE/f'{case}-power-match.log'
        if path.exists() and 'ASIC_EARLY_TIMING' in path.read_text(errors='replace'):
            cases.append(case)
    reports=[audit(case) for case in cases]
    for stem,data in [('endpoint_checks',[r for r,_ in reports]),
                      ('constant_endpoints',[row for _,group in reports for row in group])]:
        with (BASE/(stem+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
