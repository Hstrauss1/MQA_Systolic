"""Map individual d128 engines, then price parallel query contexts.

All Yosys and ABC intermediates remain inside a private temporary directory.
The default mode reads the saved component and baseline CSVs and writes projections.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT/'experimental/rtl'
OUT = ROOT/'results/stationary'
LIB = ROOT/'results/asic/platform/lib/NangateOpenCellLibrary_typical.lib'
PARTS = ('mac','v4','v8','v16')
D = 128
RAM_UM2 = 2285.32
FLOP = 4.522
LOGIC2 = 1.064
CONTEXTS = (1,2,4,8,16)
WIDTHS = (4,8,16)
HEADS = (1,2,4,32)
TOKENS = (8,16)


def read(name):
    with (OUT/f'resources_{name}.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (OUT/f'resources_{name}.csv').open('w',newline='') as f:
        dst = csv.DictWriter(f,fieldnames=rows[0])
        dst.writeheader()
        dst.writerows(rows)


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def mapped(part,portable,retain=False):
    top = 'score_mesh_mac' if part=='mac' else 'fast_vpu'
    units = ['fp32_math.v']
    if part=='mac':
        units += ['systolic_scores.v']
        params = ''
    elif part in ('wave','qstream','stripe4','lean4'):
        top = 'wave_array'
        units = ('wave_array.v interleaved_scores.v systolic_scores.v fp32_math.v '
                 'fp32_exp_pipe.v fast_vpu.v wave_banks.v sram_blackbox.v').split()
        contexts = 2 if part=='wave' else 4
        mode = '-set QSTREAM 1 ' if contexts==4 else ''
        if part in ('stripe4','lean4'):
            mode += '-set STRIPE 1 '
        if part=='lean4':
            units.append('lean_upper.v')
            mode += '-set LEAN 1 '
        params = f'chparam -set N 8 -set H 1 -set L {contexts} -set W 4 -set BARRIER 0 {mode}wave_array; '
    else:
        units += ['fp32_exp_pipe.v','fast_vpu.v']
        params = f'chparam -set LANES {int(part[1:])} {top}; '
    flags = '-nohex -nodec ' if retain else ''
    script = ('read_liberty -lib -ignore_miss_func cells.lib; read_verilog '+ ' '.join(units)+'; '
              +params+f'synth -top {top} -flatten -noabc; dfflibmap -liberty cells.lib; '
              'abc -nocleanup -liberty cells.lib -constr map.constr; '
              'clean; check -assert; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; '
              f'clean; stat -liberty cells.lib; write_verilog -noattr -noexpr {flags}net.v')
    tool = ['node',str(RTL/'portable_tool.cjs'),str(portable.resolve()),'yosys'] if portable else ['yosys']
    with tempfile.TemporaryDirectory(prefix='interleave-') as name:
        tmp = Path(name)
        for src in [*units,'map.constr']:
            shutil.copyfile(RTL/src,tmp/src)
        shutil.copyfile(LIB,tmp/'cells.lib')
        p = subprocess.run(tool+['-Q','-T','-q','-l','job.log','-p',script],cwd=tmp,
                           env=dict(os.environ,MQA_WASI_WORK='abc_work'),capture_output=True)
        log = (tmp/'job.log').read_text(errors='replace') if (tmp/'job.log').exists() else ''
        if p.returncode:
            raise RuntimeError(log[-1000:]+p.stderr.decode(errors='replace')[-1000:])
        area = float(re.findall(r'Chip area for module .*?:\s*([0-9.]+)',log)[-1])
        net = (tmp/'net.v').read_text()
        cells = re.findall(r'^\s+([A-Z][A-Z0-9_]*_X\d+)\s+',net,re.M)
        assert cells and not re.search(r'^\s*(always|initial|function)\b',net,re.M)
        source = digest([tmp/s for s in units])
        assert source == digest([RTL/s for s in units])
        lane = 1 if part=='mac' else (4 if top=='wave_array' else int(part[1:]))
        row = dict(part=part,top=top,lanes=lane,
                   cells=len(cells),dffs=sum(c.startswith('DFF') for c in cells),area_um2=area,
                   rtl_sha256=source,library_sha256=digest([tmp/'cells.lib']),
                   constraint_sha256=digest([tmp/'map.constr']),netlist_sha256=digest([tmp/'net.v']))
        if top=='wave_array':
            banks = len(re.findall(r'^\s*fakeram45_32x64\s+',net,re.M))
            assert banks==40,banks
            row.update(n=8,h=1,l=contexts,w=4,macros=banks,logic_um2=area,
                       memory_um2=banks*RAM_UM2,area_um2=area+banks*RAM_UM2)
            if retain:
                # Convert only OpenSTA/Verilog syntax following map_arrays.py.
                stem = ROOT/'results/asic'/dict(qstream='score4',wave='score2',stripe4='stripe4',lean4='lean4')[part]
                name, = re.findall(r'^module\s+(\S+?)\s*\(',net,re.M)
                if name!=top:
                    assert name.startswith('$paramod') or name.startswith(chr(92)+'$paramod')
                    net=net.replace('module '+name,'module '+top,1)
                net=net.replace('  wire signed ','  wire ')
                target=stem.with_suffix('.v')
                target.write_text(net,newline='\n')
                row['netlist_sha256']=digest([target])
                signatures = {p.relative_to(ROOT).as_posix():digest([p])
                              for p in [*[RTL/s for s in units],LIB,RTL/'map.constr']}
                meta = dict(top=top,script=script,inputs=signatures,logic_um2=area,macros=banks,
                            area_um2=row['area_um2'],netlist=row['netlist_sha256'])
                stem.with_name(stem.name+'_map.json').write_text(json.dumps(meta,indent=2))
        print(part,row['area_um2'],'um2',row['cells'],'cells',row['dffs'],'flops',flush=True)
        return row


def timeline(n,h,l,w):
    """Issue overlap is a model, including cold K shift and Q bank reuse."""
    p = min(l,w)
    t,b = D//p,D//w
    visits = n//2*(n//2+1)
    wait = sum(max(0,D-remaining*t) for remaining in range(2,n,2))
    tail = 131+h-1+21+b
    core = (visits-1)*t+wait+tail
    io = 97*n
    return dict(n=n,h=h,l=l,w=w,active=p,ii=t,visits=visits,passes=n//2,
                useful=h*n*(n+1)//2,wait=wait,tail=tail,compute=core,io=io,
                clocks=core+io,io_fraction=io/(core+io),
                mac_busy=visits*D/(core*l),vpu_busy=visits*b/core,
                score_issue_util=p/l,vpu_issue_util=p/w,
                support='inactive_lanes_bound' if l>w else ('scaled_heads' if h>2 else 'candidate'))


def physical(n,h,l,w,components):
    """A component sum plus an explicit alignment and storage allowance."""
    c = 2
    macs = c*h*l
    vpus = c*h
    mac = macs*float(components['mac']['area_um2'])
    vpu = vpus*float(components['v'+str(w)]['area_um2'])
    # N Q, N K and N V macros per stream. U has two parity groups,
    # W/2 slices of 64 bits, each 32 words deep. No double buffer.
    k,v,q = n,n,n*h
    depth = (n*(D//w)+63)//64
    u = 2*(w//2)*depth*h
    assert u==n*2*h and n%(2*(w//4))==0
    banks = k+v+q+u
    # The K shift chains, metadata, boundary skew and score merge are
    # outside the separately mapped MAC and VPU components.
    rings = 16*c*D
    meta = 64*h*n
    edges = l*(35*h*(h-1)//2 + 33*c*(c-1)//2 + 39)
    # Per-context Q and K holding words, index, chunk, valid and tags.
    edges += l*(64*h+128+7+2+2+4*16)
    v_shift = (h-1)*c*16*w
    # Six clocks between U output and input, plus three for masked bypass.
    u_shift = h*32*w*(6+3)
    delay = h*(8*65 + 8*33 + 9*38 + 33 + 4*38 + 9*64 + 32*w)
    extra = (rings+meta+edges+v_shift+u_shift+delay)*FLOP
    merge = h*c*(l*64+(l-1)*65)*LOGIC2
    logic = mac+vpu+extra+merge
    memory = RAM_UM2*banks
    return dict(macs=macs,vpus=vpus,mac_um2=mac,vpu_um2=vpu,
                k_macros=k,v_macros=v,q_macros=q,u_macros=u,macros=banks,
                ring_bits=rings,metadata_bits=meta,mesh_extra_bits=edges,
                v_shift_bits=v_shift,u_shift_bits=u_shift,score_align_bits=delay,
                extra_reg_um2=extra,merge_um2=merge,logic_um2=logic,
                memory_um2=memory,arithmetic_um2=mac+vpu,
                area_um2=logic+memory,stress_um2=logic*1.25+memory)


def traffic(n,h,l,w):
    """Bytes per clock at the dense issue limit, and 64-bit SRAM operations.

    A separate per-head M/L register store is charged for area. The Q
    request peak assumes aligned 64-bit requests every fourth beat.
    """
    p = min(l,w)
    visits = (n//2)*(n//2+1)
    keys = n*(n+1)//2
    # Upper service demand is per physical column. Q is shared along the
    # eastbound row, and stationary K/V streams are shared across heads.
    return dict(n=n,h=h,l=l,w=w,ii=D//p,q_stream_B=2*p*h,q_request_peak_B=8*p*h,
                k_taps_B=2*p*2,k_cold_peak_B=8*2,k_ring_bits=16*D*2,
                v_average_B=2*p*2,v_peak_B=2*w*2,
                u_read_average_B=4*p*h,u_write_average_B=4*p*h,
                u_read_peak_B=4*w*h,u_write_peak_B=4*w*h,
                ml_each_direction_B=8*h*p/D,
                local_dense_B=2*p*h+2*p*2+2*4*p*h,
                ingress_kv_B=16,ingress_q_B=8*h,egress_u_B=16*h,
                q_rd64=32*h*visits,q_wr64=32*h*n,k_rd64=32*n,k_wr64=32*n,
                v_rd64=32*keys,v_wr64=32*n,
                u_restore_rd64=64*h*(visits-n),u_results_rd64=64*h*n,
                u_wr64=64*h*visits)


def baselines():
    with (ROOT/'results/asic/activity_summary.csv').open(newline='') as f:
        a = {r['design']:r for r in csv.DictReader(f)}
    with (OUT/'loop_area.csv').open(newline='') as f:
        b = {r['case']:r for r in csv.DictReader(f)}
    with (OUT/'loop_checks.csv').open(newline='') as f:
        cycles = {int(r['cycles']) for r in csv.DictReader(f) if
                  r['tokens']=='8' and r['stalls']=='0' and r['reset_mid_write']=='0'}
    assert cycles=={3016}
    assert float(a['paired2']['area_um2'])==float(b['paired2']['area_um2'])
    return {'cached':(int(a['cached']['cycles']),float(a['cached']['area_um2'])),
            'paired2':(int(a['paired2']['cycles']),float(b['paired2']['area_um2'])),
            'carry0':(cycles.pop(),float(b['carry0']['area_um2']))}


def project():
    components = {r['part']:r for r in read('components')}
    assert set(components)==set(PARTS)
    assert len({r['library_sha256'] for r in components.values()})==1
    refs = baselines()
    points,ports,ratios = [],[],[]
    for n in TOKENS:
        for h in HEADS:
            for l in CONTEXTS:
                for w in WIDTHS:
                    point = timeline(n,h,l,w)
                    area = physical(n,h,l,w,components)
                    points.append(dict(**point,**area,
                        useful_per_clock=point['useful']/point['clocks'],
                        useful_per_clock_mm2=point['useful']/point['clocks']*1e6/area['area_um2']))
                    ports.append(traffic(n,h,l,w))
                    if (h,n)!=(1,8) or l>w:
                        continue
                    for design,(cycles,um2) in refs.items():
                        speed = cycles/point['clocks']
                        ratios.append(dict(reference=design,ref_cycles=cycles,ref_um2=um2,
                            l=l,w=w,clocks=point['clocks'],area_um2=area['area_um2'],
                            speed=speed,density=speed*um2/area['area_um2'],
                            stress_density=speed*um2/area['stress_um2'],
                            area_to_tie_um2=speed*um2,headroom_um2=speed*um2-area['area_um2'],
                            fit_one_reference=int(area['area_um2']<=um2),
                            copies_1mm2=int(1e6//area['area_um2']),ref_copies_1mm2=int(1e6//um2),
                            integer_rate=speed*int(1e6//area['area_um2'])/int(1e6//um2)))
    write('points',points)
    write('ports',ports)
    write('comparison',ratios)
    rows = []
    for implementation in ('wave','qstream'):
        if not (OUT/f'resources_{implementation}.csv').exists():
            continue
        full, = read(implementation)
        l = int(full['l'])
        estimate, = (r for r in points if (r['n'],r['h'],r['l'],r['w'])==(8,1,l,4))
        actual = float(full['area_um2'])
        estimate_um2 = estimate['area_um2']
        clocks = estimate['clocks']-(7*32 if implementation=='qstream' else 0)
        for ref,(cycles,um2) in refs.items():
            speed = cycles/clocks
            rows.append(dict(implementation=implementation,reference=ref,n=8,h=1,l=l,w=4,clocks=clocks,
                             mapped_um2=actual,proxy_um2=estimate_um2,
                             residual_um2=actual-estimate_um2,ref_cycles=cycles,ref_um2=um2,
                             speed=speed,density=speed*um2/actual,area_to_tie_um2=speed*um2,
                             integer_rate=speed*int(1e6//actual)/int(1e6//um2)))
    if rows:
        write('integrated',rows)
    for ref in refs:
        top = max((r for r in ratios if r['reference']==ref),key=lambda x:x['density'])
        print(ref,'best L,W',top['l'],top['w'],'rate/area ratio',round(top['density'],5))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map',nargs='+',choices=PARTS+('wave','qstream','stripe4','lean4'))
    p.add_argument('--portable',type=Path,help='directory containing synth/yowasp_yosys')
    p.add_argument('--retain',action='store_true',help='save complete score2/score4 map for STA')
    a = p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if a.map:
        rows = {r['part']:r for r in read('components')} if (OUT/'resources_components.csv').exists() else {}
        for part in a.map:
            if part in ('wave','qstream','stripe4','lean4'):
                write(part,[mapped(part,a.portable,a.retain)])
                continue
            rows[part] = mapped(part,a.portable)
            write('components',[rows[x] for x in PARTS if x in rows])
        return
    project()


if __name__=='__main__':
    main()
