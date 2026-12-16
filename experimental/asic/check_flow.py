"""Verify mapped netlists, macro geometry and Tcl sequencing without claiming a route."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import re

from platform_files import DEST, FILES, LOCK, ROOT, stage

HERE=Path(__file__).resolve().parent
OUT=DEST.parent
EXPECTED={'linked':3,'cached':22,'linked_smoke':3,'cached_smoke':22,'probe':1,'banked':7}
EXTRA={'rolling':28,'paired':34,'rolling2':22,'paired2':26,'direct':28,'cluster':34,'dual':28,'overlap':34,'fused':34,'dual_fused':28,'compact':50,'dual16':44,'compact_swap':50,'compact_direct':44}
EXPECTED.update(EXTRA)
DEFAULT=[name for name in EXPECTED if name in ('linked','cached','probe') or
         (OUT/(name+('.json' if name.endswith('_smoke') else '_map.json'))).exists()]
RAM='fakeram45_32x64'


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_views():
    lock={line.split()[1]:line.split()[0] for line in LOCK.read_text().splitlines()}
    check(set(lock)==set(FILES),'manifest mismatch')
    for name in FILES:
        stage(name,True,lock)
    pins={}
    areas={}
    for lef in sorted((DEST/'lef').glob('*.lef')):
        content=lef.read_text(encoding='utf8')
        for m in re.finditer(r'(?ms)^MACRO (\w+)[ \t]*\n(.*?)^END \1\s*$',content):
            cell,desc=m.groups()
            dims=re.search(r'SIZE ([\d.]+) BY ([\d.]+)',desc)
            check(dims,f'no dimensions {cell}')
            areas[cell]=float(dims[1])*float(dims[2])
            pins[cell]=set(re.findall(r'(?m)^\s*PIN (\w+)',desc))
    libs=set()
    for lib in (DEST/'lib').glob('*.lib'):
        libs.update(re.findall(r'(?m)^\s*cell\s*\(\s*"?(\w+)',lib.read_text(encoding='utf8')))
    check(abs(areas[RAM]-2285.32)<1e-6,'RAM dimensions')
    check({'ce_in','we_in','clk','addr_in','wd_in','w_mask_in','rd_out','VDD','VSS'}==pins[RAM],
          'RAM pin names')
    return pins,areas,libs


def verify_netlist(name,pins,areas,libs):
    probe=name=='probe'
    smoke=name.endswith('_smoke')
    src=HERE/'probe.v' if probe else OUT/(name+'.v')
    top='flow_probe' if probe else name.split('_')[0]+'_array'
    if name in EXTRA:
        from map_arrays import TOPS
        top=TOPS[name][0]
    text=src.read_text(encoding='utf8')
    if not probe:
        record=json.loads((OUT/(name+('.json' if smoke else '_map.json'))).read_text())
        check(sha(src)==record['netlist_sha256' if smoke else 'netlist'],name+' stale map')
        for path,digest in record['source_sha256' if smoke else 'inputs'].items():
            check(sha(ROOT/path)==digest,'stale input '+path)
    check(re.findall(r'(?m)^module\s+(\w+)',text)==[top],name+' top mismatch')
    check(not re.search(r'(?m)^\s*(always|initial|generate|\$\w+)\b',text),'behavioral logic')
    ports={}
    for direction,msb,lsb,names in re.findall(
            r'(?m)^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?([^;]+);',text):
        for port in names.split(','):
            ports[port.strip()]=(direction,abs(int(msb or 0)-int(lsb or 0))+1)
    check(ports['clk']==ports['reset']==('input',1),'clock/reset')
    counts=Counter()
    cells=re.finditer(r'(?ms)^[ \t]*(?!module\s)(\w+)\s+\S+\s+\((.*?)\);',text)
    for cell in cells:
        kind,connections=cell.groups()
        check(kind in pins and kind in libs,'missing LEF or Liberty view '+kind)
        found=set(re.findall(r'\.(\w+)\s*\(',connections))
        check(found and found<=pins[kind],f'bad pin {kind} {found-pins[kind]}')
        if kind==RAM:
            check(found==pins[kind]-{'VDD','VSS'},'missing RAM connection')
        counts[kind]+=1
    check(counts[RAM]==EXPECTED[name],name+' wrong bank count')
    area=sum(areas[k]*count for k,count in counts.items())
    if not probe and not smoke:
        check(abs(record['area_um2']-area)<0.01,'LEF area disagrees with map')
    return dict(case=name,top=top,sha256=sha(src),ports=ports,instances=sum(counts.values()),
                macros=counts[RAM],lef_area_um2=round(area,3))


def tcl_dry_run(name):
    # Stubs exercise Tcl expressions, file sourcing and control flow only.
    # Do not create any DEF, ODB, route, timing, or power files.
    from tkinter import Tcl
    t=Tcl()
    t.eval('''
    rename file native_file
    proc file {op args} {if {$op ne "mkdir"} {return [native_file $op {*}$args]}}
    proc exit {} {set ::stopped 1}
    proc puts {line} {lappend ::markers $line}
    proc read_sdc {name} {uplevel #0 [list source $name]}
    namespace eval ord {proc get_db_block {} {return fake_db}}
    proc fake_db {method} {return $::instances}
    proc fake_inst {method} {if {$method eq "getMaster"} {return fake_master}; return bank[incr ::num]}
    proc fake_master {method} {return fakeram45_32x64}
    proc design_is_routed {} {return 1}
    proc detailed_route_num_drvs {} {return 0}
    proc place_macro {args} {lappend ::locations [lindex $args 3]}
    set ::locations {}
    set ::num 0
    foreach command {
        read_lef read_liberty read_verilog link_design check_setup create_clock get_ports
        set_clock_uncertainty get_clocks set_clock_transition set_input_transition all_inputs
        set_input_delay set_output_delay all_outputs set_load initialize_floorplan make_tracks
        set_layer_rc set_wire_rc set_global_routing_layer_adjustment set_routing_layers tapcell
        add_global_connection global_connect set_voltage_domain define_pdn_grid add_pdn_stripe
        add_pdn_connect pdngen place_pins global_placement estimate_parasitics repair_design
        repair_tie_fanout detailed_placement check_placement report_design_area
        configure_cts_characterization clock_tree_synthesis set_propagated_clock all_clocks
        repair_timing pin_access global_route report_worst_slack detailed_route write_verilog
        define_process_corner extract_parasitics write_spef read_spef report_checks report_tns
        report_check_types check_antennas set_power_activity report_power write_def write_db
    } {proc $command {args} {return {}}}
    ''')
    t.eval(f'set ::instances [lrepeat {EXPECTED[name]} fake_inst]')
    t.eval(f'set ::env(ASIC_CASE) {name}; set ::env(ASIC_STOP) power; unset -nocomplain ::env(ASIC_VCD)')
    t.eval('source experimental/asic/flow.tcl')
    points=[tuple(map(float,t.splitlist(s))) for s in t.splitlist(t.eval('set locations'))]
    side=int(t.eval('set side'))
    check(len(points)==EXPECTED[name],name+' placements')
    for x,y in points:
        check(min(x,y)>=10 and x+36.86<=side+10 and y+62<=side+10,'RAM outside core')
    for (x,y),(a,b) in itertools.combinations(points,2):
        check(abs(x-a)>40.86 or abs(y-b)>66,name+' RAM collision including halo')
    stages=t.splitlist(t.eval('set markers'))
    check([s.split()[-1] for s in stages if s.startswith('ASIC_STAGE ')]==
          ['load','floorplan','place','cts','global','route','power'],'wrong stage sequence')
    check(stages[-1]==f'ASIC_DONE {name} power','missing final stage')
    print(name,'Tcl control-flow check only, core',side,'banks',len(points))
    return side


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',nargs='+',choices=list(EXPECTED),default=DEFAULT)
    parser.add_argument('--no-tcl',action='store_true',help='Only verify netlists and platform files')
    args=parser.parse_args()
    os.chdir(ROOT)
    views=check_views()
    designs={}
    for name in args.case:
        rec=verify_netlist(name,*views)
        if not args.no_tcl:
            rec['planned_core_side_um']=tcl_dry_run(name)
        print(name,'instances',rec['instances'],'LEF area',rec['lef_area_um2'])
        designs[name]=rec
    for name in ('linked','cached'):
        if name in designs and name+'_smoke' in designs:
            check(designs[name]['ports']==designs[name+'_smoke']['ports'],name+' proxy ports differ')
    if 'banked' in designs and 'linked' in designs:
        check(designs['banked']['ports']==designs['linked']['ports'],'banked ports differ')
    if set(args.case)==set(DEFAULT) and not args.no_tcl:
        (OUT/'input_checks.json').write_text(json.dumps(designs,indent=2)+'\n')
