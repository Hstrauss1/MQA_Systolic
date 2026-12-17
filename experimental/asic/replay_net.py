"""Replay mapped gates, checking every visible row and counting settled transitions."""
from graphlib import TopologicalSorter
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import csv
import sys

import numpy as np
from map_arrays import ROOT, OUT, TOPS
sys.path.insert(0,str(ROOT/'experimental/rtl'))
import power_pe
import power_internal_lib
power_pe.LIB=power_internal_lib.LIB=OUT/'platform/lib/NangateOpenCellLibrary_typical.lib'
from power_pe import gate_expression,read_power_lib
from power_internal_lib import read_arcs
from liberty_sensitivity import coefficients, ram_costs, dff_cost, TIES, RAM, FLOP


def vcd(path):
    # Capture the values present at each rising edge. A don't-care signal
    # holds its last driven binary value. Initial don't-cares start low.
    ids={}
    active=False
    for line in path.read_text().splitlines():
        if line.startswith('$var'):
            _,_,width,key,name,*_=line.split()
            ids[key]=(name,int(width))
        if line.startswith('#'):
            if not active:
                active=True
                signals={p:0 for p,_ in ids.values()}
                rising=False
            if rising:
                yield signals.copy()
                rising=False
        if not active or not line or line[0] not in '01xzb':
            continue
        if line.startswith('b'):
            value,key=line[1:].split()
        else:
            value,key=line[0],line[1:]
        name,w=ids[key]
        if name=='clk' and value=='1':
            rising=True
        if not ('x' in value or 'z' in value):
            signals[name]=int(value,2)
    if rising:
        yield signals.copy()


def read(s,bits):
    return sum(s[b]<<i for i,b in enumerate(bits))


class Simulator:
    def __init__(self,name):
        self.name=name
        self.voltage,lib=read_power_lib()
        meta=json.loads((OUT/f'{name}_map.json').read_text())
        assert meta['netlist']==hashlib.sha256((OUT/(name+'.v')).read_bytes()).hexdigest()
        data=json.loads((OUT/f'{name}_gates.json').read_bytes())['modules'][meta.get('graph_top',TOPS[name][0])]
        self.ports={k:p['bits'] for k,p in data['ports'].items()}
        self.clk,=self.ports['clk']
        graph=TopologicalSorter()
        drivers={}
        caps=Counter()
        ff=[]
        assigns={}
        self.kinds=Counter()
        self.rom=[]
        self.enable={}
        self.fanout=Counter()
        output_clocks=[]
        self.leak=0.
        self.ties={}
        for k,spec in data['ports'].items():
            if spec['direction']=='output':
                for b in spec['bits']:
                    caps[b]+=5
        for cell in data['cells'].values():
            kind=cell['type']
            if kind=='$scopeinfo':
                continue
            self.kinds[kind]+=1
            conn=cell['connections']
            if kind==RAM:
                assert conn['clk']==[self.clk]
                self.rom.append(conn)
                continue
            pins={p:x[0] for p,x in conn.items() if x}
            assert all(isinstance(b,int) for b in pins.values())
            leak,ins,outs=lib[kind]
            if kind in TIES:
                self.ties[pins['Z']]=int(kind=='LOGIC1_X1')
                continue
            assert np.isfinite(leak),kind
            self.leak+=leak
            for p,cap in ins.items():
                caps[pins[p]]+=cap
            if kind=='CLKGATE_X1':
                assert pins['CK']==self.clk and pins['GCK'] not in self.enable
                self.enable[pins['GCK']]=pins['E']
                continue
            if kind==FLOP:
                self.fanout[pins['CK']]+=1
                for pin in ('Q','QN'):
                    if pin in pins:
                        ff.append((pins[pin],pins['D'],int(pin=='QN')))
                        output_clocks.append(pins['CK'])
                continue
            for p,expr in outs.items():
                if p not in pins:
                    continue
                b=pins[p]
                drivers[b]=kind
                graph.add(b,*(pins[i] for i in ins))
                assigns[b]=f' n[{b}]=({gate_expression(expr,pins)})&1'
        assert len(self.rom)==meta['macros']
        self.length=max([b for x in data['netnames'].values() for b in x['bits'] if isinstance(b,int)])+1
        assert set(self.fanout)-{self.clk}==set(self.enable)
        self.ck_index=np.array([self.enable.get(c,self.clk) for c in output_clocks],dtype='int64')
        self.unconditional=self.ck_index==self.clk
        driven=set(drivers)|set(self.ties)|{d for d,s,i in ff}|set(self.enable)
        driven.update(b for p in data['ports'].values() if p['direction']=='input' for b in p['bits'])
        driven.update(b for r in self.rom for b in r['rd_out'])
        assert set(caps)<=driven,set(caps)-driven
        self.cap=np.zeros(self.length)
        for b,c in caps.items():
            if b!=self.clk:
                self.cap[b]=c
        self.dst,self.src,self.inv=np.array(ff,dtype='int64').T
        self.inv=self.inv.astype(np.uint8)
        self.kinds_total=sum(self.kinds.values())
        schedule=[assigns[b] for b in graph.static_order() if b in assigns]
        self.func=[]
        for i in range(0,len(schedule),3000):
            env={'__builtins__':{}}
            exec('def settle(n):\n'+'\n'.join(schedule[i:i+3000]),env)
            self.func.append(env['settle'])
        arcs=read_arcs(set(self.kinds)-set(TIES)-{RAM,'CLKGATE_X1'})
        e=coefficients(arcs,0.03,5.0)
        self.out_energy=np.zeros(self.length)
        for b,kind in drivers.items():
            self.out_energy[b]=e[kind]
        self.dff=arcs[FLOP]
        self.ckcap=lib[FLOP][1]['CK']
        self.ffd=np.array(
            [x['connections']['D'][0] for x in data['cells'].values() if x['type']==FLOP])
        self.ram=ram_costs()
        self.leak+=len(self.rom)*self.ram[-1]
        print(name,self.kinds_total,'cells',len(self.rom),'SRAMs',flush=True)

    def replay(self,label,expected,variant=None,*,boundaries=()):
        name=self.name
        trace=variant or {'banked':'linked','direct':'paired','cluster':'paired'}.get(name,name)
        tokens=int(expected['tokens'])
        heads=int(expected.get('heads',1))
        folder=OUT.parent/'cluster' if tokens==16 else OUT
        path=folder/f'{trace}_{label}.vcd'
        cells=[dict() for r in self.rom]
        n=bytearray(self.length)
        for k,v in self.ties.items():n[k]=v
        a=np.frombuffer(n,dtype=np.uint8)
        prev=a.copy()
        toggles=np.zeros(self.length,dtype='i8')
        count=0
        out=[]
        ids=[]
        active=False
        streaming=name in ('linked','banked')
        beat=[]
        reading=writing=0
        pre_reads=pre_writes=0
        self.clock_events=Counter()
        self.ram_events=[]
        self.windows={0:(toggles.copy(),Counter())} if boundaries else {}
        gate_bits=list(self.enable.values())
        for input_values in vcd(path):
            for pin,x in input_values.items():
                if pin=='clk':
                    continue
                for b in self.ports[pin]:
                    n[b]=x&1
                    x>>=1
            for f in self.func:f(n)
            def get(p):
                return read(n,self.ports[p])
            # Exclude reset tests and invalid command checks from every DUT.
            active=active or bool(get('load' if streaming else 'kv_valid'))
            if active:
                assert not get('reset')
                toggles+=a^prev
                count+=1
                if gate_bits:
                    # An active-high latch ICG sees the stable enable just
                    # before this rising edge. Only enabled flops advance.
                    self.clock_events.update(c for c,p in self.enable.items() if n[p])
                    self.ram_events.append([(n[r['ce_in'][0]],n[r['we_in'][0]]) for r in self.rom])
                    if count in boundaries:
                        self.windows[count]=(toggles.copy(),self.clock_events.copy())
                if not streaming:
                    if get('out_valid') and get('out_ready'):
                        if get('out_meta'):
                            assert not beat
                            ids.append(get('out_index'))
                            m,l=get('out_m'),get('out_l')
                            beat=[[(m>>(32*h))&0xffffffff,(l>>(32*h))&0xffffffff] for h in range(heads)]
                        else:
                            u=get('out_u')
                            for h in range(heads):
                                beat[h].extend((u>>(128*h+32*i))&0xffffffff for i in range(4))
                            if get('out_last'):
                                assert all(len(row)==130 for row in beat)
                                out.append([word for row in beat for word in row])
                                beat=[]
                else:
                    if get('live') and get('u_valid') and get('u_ready'):
                        u=get('u_out')
                        beat.extend((u>>(32*i))&0xffffffff for i in range(4))
                    if get('live') and get('done_valid') and get('done_ready'):
                        assert len(beat)==128
                        out.append([get('m_out'),get('l_out')]+beat)
                        beat=[]
            prev[:]=a
            # Sample all DFF and SRAM inputs before changing any outputs.
            updates=[]
            next_ff=a[self.src]^self.inv
            if gate_bits:
                open_gate=self.unconditional | (a[self.ck_index]!=0)
                next_ff=np.where(open_gate,next_ff,a[self.dst])
            for r,store in zip(self.rom,cells):
                if not n[r['ce_in'][0]]:
                    continue
                addr=read(n,r['addr_in'])
                if n[r['we_in'][0]]:
                    assert read(n,r['w_mask_in'])==(1<<64)-1
                    store[addr]=a[r['wd_in']]
                    writing+=int(active)
                    pre_writes+=int(not active)
                else:
                    reading+=int(active)
                    pre_reads+=int(not active)
                    if addr in store:
                        updates.append((r['rd_out'],store[addr]))
            a[self.dst]=next_ff
            for bits,data in updates:
                a[bits]=data
        if streaming:
            assert len(out)==20,len(out)
            final={}
            j=0
            for base in range(0,8,2):
                for i in range(base,8):
                    final[i]=out[j]
                    j+=1
            out=[final[i] for i in range(8)]
        else:
            assert sorted(ids)==list(range(tokens)) and len(out)==tokens
            out=[x for _,x in sorted(zip(ids,out))]
        assert len(out)==tokens,len(out)
        digest=hashlib.sha256(np.array(out,dtype='<u4').tobytes()).hexdigest()
        assert digest==expected['output_sha256'],(digest,expected['output_sha256'])
        cycles=int(expected[trace+'_cycles'])
        assert cycles==count,(count,cycles)
        ckcap,ckfj,othercap,otherfj,_=self.ram
        voltage=self.voltage
        pins=[b for r in self.rom for p in ('ce_in','we_in','addr_in','wd_in') for b in r[p]]
        rate=toggles[self.ffd].mean()/count
        clock,data=dff_cost(self.dff,rate,.03,5.)
        self.gate_toggles={c:int(toggles[p]) for c,p in self.enable.items()}
        energy=dict(logic=float(toggles@self.out_energy)/count,
                    charge=float(toggles@self.cap)*.5*voltage**2/count,
                    clock=len(self.ffd)*(clock+self.ckcap*voltage**2),data=len(self.ffd)*data,
                    ram_clock=len(self.rom)*(ckfj+ckcap*voltage**2),
                    ram_data=toggles[pins].mean()/count*len(self.rom)*(otherfj+.5*othercap*voltage**2))
        dynamic=sum(energy.values())*(1000/6)*1e-9
        leakage=self.leak*1e-9
        assert dynamic>0 and leakage>0,(energy,dynamic,leakage)
        return dict(design=variant or name,source=label,cycles=cycles,sampled_cycles=count,
                    output_sha256=digest,ram_reads=reading,ram_writes=writing,
                    pre_reads=pre_reads,pre_writes=pre_writes,
                    flop_data_activity=rate,**{k+'_fj_cycle':v for k,v in energy.items()},
                    dynamic_w=dynamic,leakage_w=leakage,total_w=dynamic+leakage)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    args=p.parse_args()
    with (OUT/'rtl.csv').open() as f:
        reference={r['source']:r for r in csv.DictReader(f) if r['tokens']=='8'}
    for group,filename in [(('rolling','paired','direct','cluster'),'rtl_pair.csv'),
                           (('dual','dual_serial'),'rtl_dual.csv'),
                           (('overlap',),'rtl_overlap.csv'),
                           (('fused',),'rtl_fused.csv'),
                           (('dual_fused','dual_fused_serial'),'rtl_dual_fused.csv'),
                           (('rolling2','paired2'),'rtl_many.csv')]:
        if not set(group).intersection(args.names):
            continue
        with (OUT/filename).open() as f:
            for r in csv.DictReader(f):
                ref=reference[r['source']]
                assert r['output_sha256']==ref['output_sha256']
                ref.update(r)
    large={}
    if {'compact','dual16','compact_swap','compact_direct'}.intersection(args.names):
        for top in ('compact','dual16','compact_swap','compact_direct'):
            with (OUT.parent/'cluster'/(top+'.csv')).open() as f:
                for r in csv.DictReader(f):
                    assert r['tokens']=='16' and r['window_start']=='2032'
                    ref=large.setdefault(r['source'],r)
                    assert ref['output_sha256']==r['output_sha256']
                    ref.update(r)
    multi={}
    if {'h4_direct','h4_dual'}.intersection(args.names):
        for top in ('h4_direct','h4_dual'):
            with (OUT.parent/'cluster'/(top+'.csv')).open() as f:
                for r in csv.DictReader(f):
                    assert r['tokens']=='16' and r['window_start']=='2032' and r['heads']=='4'
                    ref=multi.setdefault(r['source'],r)
                    assert ref['output_sha256']==r['output_sha256']
                    ref.update(r)
    for name in args.names:
        expected=multi if name.startswith('h4_') else large if name in ('compact','dual16','compact_swap','compact_direct') else reference
        model=Simulator(name.removesuffix('_serial'))
        rows=[]
        for label in ('baseline','reuse'):
            row=model.replay(label,expected[label],name if name.endswith('_serial') else None)
            print(name,label,row['total_w'],row['output_sha256'],flush=True)
            rows.append(row)
            with (OUT/(name+'_activity.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=row)
                w.writeheader()
                w.writerows(rows)
        del model
