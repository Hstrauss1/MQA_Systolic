"""Verify scaled gate outputs and produce direct pin annotations for OpenSTA."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from routed_activity import Routed, read, vcd
from kv_map import BASE, TOPS, FAST_TOPS


def replay(top,graph,trace,mode='causal'):
    label='settled' if mode=='causal' else mode
    expected_mode=(int(mode!='dense'),int(mode=='decode'))
    records=csv.DictReader((BASE.parent/'kv_stationary'/f'{top}.csv').read_text().splitlines())
    row,=[r for r in records if r['case']=='random' and (int(r['causal']),int(r['decode']))==expected_mode]
    g=Routed(graph,top,gated=False)
    n=bytearray(g.length)
    a=np.frombuffer(n,dtype='u1')
    a[g.dst]=g.inv
    for b,x in g.ties.items():
        a[b]=x
    prev=a.copy()
    delta=np.zeros(g.length,dtype='i8')
    duty=np.zeros_like(delta)
    banks=[{} for _ in g.rams]
    states=np.zeros((2,4,130),dtype='<u4')
    seen=set()
    count=reads=writes=0
    requested=[0,0,0]
    lanes=0
    prior={}
    def get(port):
        return read(n,g.ports[port])
    for t,values in enumerate(vcd(trace)):
        assert g.inputs<=values.keys()
        for pin in g.inputs:
            value=values[pin]
            for b in g.ports[pin]:
                n[b]=value&1
                value>>=1
        for f in g.func:
            f(n)
        assert get('clk') and (get('start')==(t==3)) and (get('reset')==(t<3))
        if t>=4:
            assert (get('causal'),get('decode'))==expected_mode
            if top in FAST_TOPS:
                # The external SRAM link can serve two 128-bit reads at once.
                enables=[get('load'),get('load_v'),bool(get('q_en'))]
                assert sum(enables)<=2,(mode,t)
                requested=[n+en for n,en in zip(requested,enables)]
                lanes+=get('q_en').bit_count() if top=='kvfast' else 4*get('q_en')
                # vcd() yields after NBA updates. Compare a gate's pre-edge
                # request with the trace just after the previous rising edge.
                active=['load','load_v','q_en','out_valid']
                if any(enables[:2]):
                    active+=['pass_idx','kv_addr']
                if enables[2]:
                    active+=['q_idx']+(['q_tag'] if 'q_tag' in g.ports else [])
                if get('out_valid'):
                    active+=['out_tag','out_idx']
                for pin in active:
                    assert get(pin)==prior[pin],(mode,t,pin,get(pin),prior[pin])
            delta+=a^prev
            duty+=a
            count+=1
            if get('out_valid'):
                q,i=get('out_tag'),get('out_idx')
                assert (q,i) not in seen
                seen.add((q,i))
                result=[get(p) for p in ('m_out','l_out','u_out')]
                for h in range(2):
                    for j in range(2):
                        v=(result[j]>>(32*h))&0xffffffff
                        assert i==0 or states[h,q,j]==v
                        states[h,q,j]=v
                    for j in range(4):
                        states[h,q,2+4*i+j]=(result[2]>>(128*h+32*j))&0xffffffff
        prior=values
        prev[:]=a
        assert np.all(a[g.ck])
        next_reg=a[g.src]^g.inv
        for bank,ram in zip(banks,g.rams):
            assert n[ram['clk'][0]]
            if n[ram['ce_in'][0]]:
                addr=read(n,ram['addr_in'])
                if n[ram['we_in'][0]]:
                    assert read(n,ram['w_mask_in'])==2**64-1
                    bank[addr]=a[ram['wd_in']]
                    writes+=int(t>=4)
                else:
                    reads+=int(t>=4)
                    # Inactive lanes may speculatively read unused entries.
                    # Unknown cold data is zero for transition accounting.
                    a[ram['rd_out']]=bank.get(addr,0)
        a[g.dst]=next_reg
    ids=[3] if mode=='decode' else range(4)
    digest=hashlib.sha256(states[:,ids,:].tobytes()).hexdigest()
    assert count==int(row['cycles']) and seen=={(q,i) for q in ids for i in range(32)},(count,len(seen))
    assert digest==row['state_sha256'],(digest,row['state_sha256'])
    pins=g.annotate(graph.parent/(label+'.pins'),delta,duty,count)
    stats=dict(top=top,cycles=count,cells=len(g.cells),flops=g.nff,banks=len(g.rams),
               reads=reads,writes=writes,pins=pins,state_sha256=digest)
    if top in FAST_TOPS:
        assert requested[:2]==[64,64],requested
        assert lanes*4==int(row['head_queries'])*256
        stats.update(mode=mode,input_sha256=row['input_sha256'],requests=requested,
                     input_bytes=lanes*4+16*sum(requested[:2]))
    (graph.parent/(label+'.json')).write_text(json.dumps(stats,indent=2)+'\n')
    print(f'VERIFIED {top} cycles={count} states={digest} reads={reads} writes={writes} pins={pins}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('top',choices=TOPS)
    parser.add_argument('--graph',type=Path)
    parser.add_argument('--vcd',type=Path)
    parser.add_argument('--mode',choices=('causal','dense','decode'),default='causal')
    args=parser.parse_args()
    suffix='' if args.mode=='causal' else '-'+args.mode
    replay(args.top,args.graph or BASE/'runs'/args.top/'routed.json',
           args.vcd or BASE/(args.top+suffix+'-activity')/'ports.vcd',args.mode)
