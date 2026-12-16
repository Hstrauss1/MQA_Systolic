"""Technology-map both two-column tops with the same Yosys and Liberty settings."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/asic'
SHARED='fp32_math fp32_exp fp32_exp_pipe attention_pe sram_blackbox'
TOPS={'linked':('linked_array','payload_sram linked_pe linked_array','-set SRAM 1'),
      'banked':('banked_array','payload_sram linked_pe stationary_kv_sram','-set SRAM 1'),
      'rolling':('cached_roll','cached_store cached_pe cached_roll','-set N 8 -set F 4'),
      'paired':('cached_pair','cached_store cached_pe cached_pair','-set N 8 -set F 4 -set RELAY_SRAM 1'),
      'direct':('cached_direct','cached_store cached_pe cached_direct','-set N 8 -set F 4'),
      'compact':('cached_compact','cluster_fused_pe cached_pair cached_compact','-set N 16 -set F 4'),
      'compact_direct':('cached_compact_direct','cluster_fused_pe cached_compact_direct','-set N 16 -set F 4'),
      'compact_swap':('cached_compact_swap','cluster_fused_pe cached_pair cached_compact cached_compact_swap','-set N 16 -set F 4'),
      'h4_direct':('cached_compact_direct','cluster_fused_pe cached_compact_direct','-set N 16 -set F 4'),
      'h4_dual':('compact_dual_h4','cluster_fused_pe compact_dual_h4','-set N 16 -set F 4 -set K 2'),
      'dual16':('compact_dual16','cluster_fused_pe compact_dual16','-set N 16 -set F 4 -set K 2'),
      'cluster':('cached_cluster','cached_store cached_pe cached_pair cached_cluster','-set N 8 -set F 4 -set K 2'),
      'overlap':('cached_cluster_overlap','cached_store cached_pe cached_pair cached_cluster cached_cluster_overlap','-set N 8 -set F 4 -set K 2'),
      'fused':('cached_cluster_fused','cached_store cached_pe cached_pair cached_cluster cached_cluster_overlap cluster_fused_pe cached_cluster_fused','-set N 8 -set F 4 -set K 2'),
      'dual_fused':('dual_fused','cluster_fused_pe dual_fused','-set N 8 -set F 4 -set K 2'),
      'dual':('cached_dual','cached_store cached_pe cached_dual','-set N 8 -set F 4'),
      'rolling2':('cached_many_roll','cached_store cached_pe cached_many_roll','-set N 8 -set F 4'),
      'paired2':('cached_many','cached_store cached_pe cached_pair cached_many','-set N 8 -set F 4'),
      'cached':('cached_array','cached_store cached_pe cached_array','-set N 8 -set F 4')}


def run(case,prefix,finish=False):
    top,units,extra=TOPS[case]
    units=(SHARED+' '+units).split()
    files=[f'experimental/rtl/{s}.v' for s in units]
    if case=='banked':
        from banked import generate
        files.append(generate().relative_to(ROOT).as_posix())
    columns=4 if case in ('paired','rolling','direct','cluster','dual','overlap','fused','dual_fused','compact','dual16','compact_swap','compact_direct','h4_direct','h4_dual') else 2
    heads=4 if case.startswith('h4_') else 1
    lib='results/asic/platform/lib/NangateOpenCellLibrary_typical.lib'
    sig={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files+[lib,'experimental/rtl/map.constr']}
    target='results/asic/'+case
    script=(f'read_liberty -lib -ignore_miss_func {lib}; read_verilog {" ".join(files)}; '
            f'chparam -set W 4 -set H {heads} -set C {columns} {extra} {top}; '
            f'synth -top {top} -flatten -noabc; dfflibmap -liberty {lib}; '
            f'abc -nocleanup -liberty {lib} -constr experimental/rtl/map.constr; '
            f'clean; check -assert; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; '
            f'clean; stat -liberty {lib}; '
            f'write_verilog -noattr -noexpr -nohex -nodec {target}.v')
    tool=['node','experimental/rtl/portable_tool.cjs',str(prefix.resolve()),'yosys'] if prefix else ['yosys']
    OUT.mkdir(parents=True,exist_ok=True)
    if not finish:
        with (OUT/(case+'.inputs')).open('w') as f:
            json.dump(sig,f)
        with (OUT/(case+'.stdout')).open('wb') as f:
            subprocess.run(tool+['-Q','-T','-q','-l',target+'.log','-p',script],stdout=f,stderr=subprocess.STDOUT,
                           check=True,cwd=ROOT,env=dict(os.environ,MQA_WASI_WORK=target+'_tmp'))
    saved=OUT/(case+'.inputs')
    if saved.exists():
        assert json.loads(saved.read_text())==sig,'Sources changed during synthesis'
    data=(OUT/(case+'.v')).read_text()
    # Yosys chparam sometimes retains its generated top identifier.
    # Only change the single top declaration, never an internal cell name.
    modules=re.findall(r'^module\s+(\S+?)\s*\(',data,re.M)
    assert len(modules)==1,modules
    if modules[0]!=top:
        assert modules[0].startswith(r'\$paramod') and modules[0].endswith(chr(92)+top)
        data=data.replace('module '+modules[0],'module '+top,1)
    # OpenSTA 2024 has no signed-wire syntax. These are structural,
    # already-mapped nets with no remaining arithmetic expressions.
    assert not re.search(r'^\s*(always|initial|function)\b',data,re.M)
    data=data.replace('  wire signed ','  wire ')
    (OUT/(case+'.v')).write_text(data,newline='\n')
    assert 'module '+top in data and 'fakeram45_32x64' in data
    log=(OUT/(case+'.log')).read_text()
    area=float(re.findall(r'Chip area for module .*?:\s*([0-9.]+)',log)[-1])
    count=len(re.findall(r'^\s*fakeram45_32x64\s+',data,re.M))
    assert count==dict(linked=3,cached=22,banked=7,rolling=28,paired=34,rolling2=22,paired2=26,direct=28,cluster=34,dual=28,overlap=34,fused=34,dual_fused=28,compact=50,dual16=44,compact_swap=50,compact_direct=44,h4_direct=80,h4_dual=80)[case],count
    manifest=dict(top=top,script=script,inputs=sig,logic_um2=area,macros=count,
                  area_um2=area+count*36.86*62,
                  netlist=hashlib.sha256((OUT/(case+'.v')).read_bytes()).hexdigest())
    (OUT/(case+'_map.json')).write_text(json.dumps(manifest,indent=2))
    print(case,area,count,manifest['area_um2'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--portable',type=Path)
    p.add_argument('--case',choices=TOPS)
    p.add_argument('--finish',action='store_true',help='Check an existing freshly mapped netlist')
    args=p.parse_args()
    for case in [args.case] if args.case else ['linked','cached']:
        run(case,args.portable,args.finish)
