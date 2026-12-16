"""Insert one Nangate latch ICG per physical bank. Verify the transformed connectivity
and replay the complete transitive mapped control cones for each workload."""
import argparse
import csv
from collections import Counter
from graphlib import TopologicalSorter
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

os.environ['OPENBLAS_NUM_THREADS']='1'
from equal_power import BASE,save
from check_flow import check,sha
from map_arrays import ROOT
from replay_net import vcd
from power_pe import gate_expression
import power_pe
from check_icarus import standalone

HERE=Path(__file__).resolve().parent
LIB=BASE/'platform/lib/NangateOpenCellLibrary_typical.lib'
RAM='fakeram45_32x64'
ICG='CLKGATE_X1'
CASES=('linked','banked','cached','rolling','paired','rolling2','paired2','direct')
SOURCES=('baseline','reuse')
MACRO=re.compile(r'(?ms)^  fakeram45_32x64 (\S+)\s+\((.*?)\);')


def insert(name,meta):
    path=BASE/(name+'.v')
    check(sha(path)==meta['netlist'],'stale map')
    orig=path.read_text(encoding='utf8')
    check('mqa_gate_' not in orig and ICG not in orig,'gate name collision')
    banks={}
    def change(m):
        bank=m[1].lstrip('\\')
        ce=re.search(r'\.ce_in\(([^)]+)\)',m[2])[1]
        check(ce.strip() and bank not in banks and m[0].count('.clk(clk)')==1,'bad port')
        k=len(banks)
        banks[bank]=ce
        gate=(f'  wire mqa_gate_ck{k};\n'
              f'  {ICG} mqa_gate_icg{k} (.CK(clk), .E({ce}), .GCK(mqa_gate_ck{k}));\n')
        return gate+m[0].replace('.clk(clk)',f'.clk(mqa_gate_ck{k})')
    modified=MACRO.sub(change,orig)
    target=BASE/('gated_'+name+'.v')
    target.write_text(modified,encoding='utf8',newline='\n')
    v=target.read_text(encoding='utf8')
    # Independently re-read each explicit clock connection and verify all
    # original source bytes are preserved after removing the exact edit.
    gates=re.findall(r'(?m)^  CLKGATE_X1 mqa_gate_icg(\d+) \(\.CK\(clk\), \.E\(([^)]*)\), \.GCK\(mqa_gate_ck(\d+)\)\);$',v)
    check(len(gates)==len(banks)==meta['macros'],'wrong count')
    for m,(idx,ce,out) in zip(MACRO.finditer(v),gates):
        check(idx==out and ce==banks[m[1].lstrip('\\')] and f'.ce_in({ce})' in m[2],
              'enable connectivity')
        check(f'.clk(mqa_gate_ck{idx})' in m[2],'gated output connectivity')
    check(Counter(re.findall(r'\bmqa_gate_ck(\d+)\b',v))==Counter(
        {str(k):3 for k in range(len(banks))}),'expected single fanout')
    undo=re.sub(r'(?m)^  (?:wire mqa_gate_ck|CLKGATE_X1 mqa_gate_icg).*\n','',v)
    check(re.sub(r'\.clk\(mqa_gate_ck\d+\)','.clk(clk)',undo)==orig,'unexpected netlist change')
    return list(banks),sha(target)


def cone(name,top,banks,lib):
    # Stream each driver, retaining file offsets instead of the full Yosys
    # object graph. Follow DFF data recursively starting from CE and WE.
    path=BASE/f'{name}_gates.json'
    with path.open('rb') as fd,mmap.mmap(fd.fileno(),0,access=mmap.ACCESS_READ) as buf:
        start=buf.find(b'    "'+top.encode()+b'": {')
        first=buf.find(b'      "cells": {',start)
        last=buf.find(b'\n      },',first)
        check(0<start<first<last,'unsupported Yosys format')
        ports=json.loads(buf[buf.find(b'"ports": {',start)+9:first].strip().rstrip(b','))
        inputs={k:v['bits'] for k,v in ports.items() if v['direction']=='input'}
        driven={b for bits in inputs.values() for b in bits}
        offsets={}
        ram={}
        for m in re.compile(rb'\n        "([^"]+)": \{\n').finditer(buf,first,last):
            end=buf.find(b'\n        }',m.end())
            chunk=buf[m.end():end]
            if b'"type": "fakeram45_32x64"' in chunk:
                ram[m[1].decode()]=json.loads(b'{'+chunk+b'}')['connections']
                continue
            for out in re.finditer(rb'"(?:Z|ZN|Q|QN)": \[ (\d+) \]',chunk):
                offsets[int(out[1])]=(m.end(),end)
        check(set(ram)==set(banks),'bank names differ from Yosys')
        pairs=[(ram[n]['ce_in'][0],ram[n]['we_in'][0]) for n in banks]
        todo=[b for pair in pairs for b in pair]
        graph=TopologicalSorter()
        expr={}
        ff={}
        seen=set()
        while todo:
            bit=todo.pop()
            if bit in seen or bit in driven:
                continue
            seen.add(bit)
            a,b=offsets[bit]
            cell=json.loads(b'{'+buf[a:b]+b'}')
            kind=cell['type']
            pins={p:x[0] for p,x in cell['connections'].items() if x}
            if kind=='DFF_X1':
                check(pins['CK']==inputs['clk'][0],'off-clock data')
                ff[bit]=(pins['D'],int(pins.get('QN')==bit))
                todo.append(pins['D'])
            elif kind in ('LOGIC0_X1','LOGIC1_X1'):
                expr[bit]=kind[5]
                graph.add(bit)
            else:
                _,ins,outs=lib[kind]
                pred=[pins[i] for i in ins]
                graph.add(bit,*pred)
                todo.extend(pred)
                [out]=[p for p in outs if pins.get(p)==bit]
                expr[bit]=gate_expression(outs[out],pins)
    order=list(graph.static_order())
    code='\n'.join(f' n[{i}]=({expr[i]})&1' for i in order if i in expr)
    env={'__builtins__':{}}
    exec('def settle(n):\n'+code,env)
    return inputs,pairs,env['settle'],ff,max(seen|driven)+1,len(expr)


def control(name,source,model):
    inputs,pairs,settle,ff,size,_=model
    n=bytearray(size)
    streaming=name in ('linked','banked')
    src={'banked':'linked','direct':'paired','cluster':'paired'}.get(name,name)
    active=False
    req=[]
    folder=BASE.parent/'cluster' if src in ('compact','dual16','compact_swap','compact_direct','h4_direct','h4_dual') else BASE
    for values in vcd(folder/f'{src}_{source}.vcd'):
        for p,x in values.items():
            if p!='clk':
                for i,b in enumerate(inputs[p]):
                    n[b]=(x>>i)&1
        settle(n)
        active=active or bool(values['load' if streaming else 'kv_valid'])
        ce=sum(n[c]<<i for i,(c,w) in enumerate(pairs))
        we=sum(n[w]<<i for i,(c,w) in enumerate(pairs))
        if active:
            req.append((ce,we))
        elif ce:
            print('excluded before measurement',name,source,ce,we,flush=True)
        future=[n[d]^inv for d,inv in ff.values()]
        for q,v in zip(ff,future):
            n[q]=v
    return req


def run_hdl(library,lines,stem='gated'):
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        trace=work/'events.hex'
        trace.write_text(''.join(f'{c:x} {w:x}\n' for c,w in lines))
        target=work/'dut.vvp'
        files=[HERE/'gate_sram_tb.sv',ROOT/'experimental/rtl/sram_model.sv']
        if library:
            vvp,env=standalone(library.resolve(),work,target,'tb_gate_sram',files)
        else:
            subprocess.run(['iverilog','-g2012','-s','tb_gate_sram','-o',target,*files],check=True)
            vvp,env='vvp',None
        result=subprocess.check_output([vvp,target],env=env,cwd=work,text=True)
        check(f'PASS {len(lines)} cycles' in result,'missing simulation completion')
        expected=sum(ce.bit_count() for ce,we in lines)
        check(f'PASS {len(lines)} cycles {expected} pulses' in result and
              'PASS final readback' in result,'clock pulse mismatch')
        (BASE/(stem+'_icarus.log')).write_text(result)
        print(result,flush=True)


def run(library,stem='gated'):
    power_pe.LIB=LIB
    _,lib=power_pe.read_power_lib()
    rows=[]
    traces=[]
    for name in CASES:
        meta=json.loads((BASE/f'{name}_map.json').read_text())
        check(meta['inputs'][LIB.relative_to(ROOT).as_posix()]==sha(LIB),'wrong library')
        banks,digest=insert(name,meta)
        model=cone(name,meta['top'],banks,lib)
        print(name,'CE/WE cone',len(model[3]),'DFF outputs',model[5],'combinational cells',flush=True)
        for source in SOURCES:
            req=control(name,source,model)
            prev=0
            count=[Counter() for n in banks]
            for ce,we in req:
                for k,bank in enumerate(count):
                    if ce>>k&1:
                        bank['writes' if we>>k&1 else 'reads']+=1
                    if (prev^ce)>>k&1:
                        bank['rises' if ce>>k&1 else 'falls']+=1
                prev=ce
            for bank,c in zip(banks,count):
                rows.append(dict(design=name,source=source,bank=bank,sampled_cycles=len(req),
                    reads=c['reads'],writes=c['writes'],ce_rises=c['rises'],ce_falls=c['falls'],
                    orig_sha256=meta['netlist'],gated_sha256=digest))
            print(source,len(req),'cycles',sum(r['reads'] for r in count),'reads',
                  sum(r['writes'] for r in count),'writes',flush=True)
            assert len(banks)<=80
            traces.extend(req)
    save(BASE/(stem+'_banks.csv'),rows)
    run_hdl(library,traces,stem)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows-library',type=Path)
    run(p.parse_args().windows_library)
