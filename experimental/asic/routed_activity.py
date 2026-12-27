"""Zero-delay replay of the routed structural netlist, including CTS and RAM.
Deliver settled transition counts for every connected instance pin to OpenSTA.
"""
import argparse
from collections import Counter
import csv
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from map_arrays import ROOT, OUT
from replay_net import vcd, read
import power_pe

RAM='fakeram45_32x64'
ICG='CLKGATE_X1'


def all_pins(connections):
    for p,bits in connections.items():
        for i,b in enumerate(bits):
            if type(b)!=int:
                raise ValueError(f'untied pin {p} = {b}')
            yield (p if len(bits)==1 else f'{p}[{i}]'),b


class Routed:
    def __init__(self,graph,top,*,gated=True):
        self.d=json.loads(graph.read_bytes())['modules'][top]
        self.ports={k:p['bits'] for k,p in self.d['ports'].items() if k not in ('VSS','VDD')}
        self.inputs={k for k,p in self.d['ports'].items() if p['direction']=='input' and k in self.ports}
        self.clk,=self.ports['clk']
        self.ties={}
        self.cells={}
        self.rams=[]
        self.clocks={self.clk}
        self.registers=[]
        self.gates=[]
        lib=power_pe.read_power_lib()[1]
        graph=TopologicalSorter()
        drivers=set()
        assigns={}
        kinds=Counter()
        bits=set(b for p,b in all_pins(self.ports))
        for inst,obj in self.d['cells'].items():
            kind=obj['type']
            conn=obj['connections']
            if kind=='$scopeinfo' or not conn:
                continue
            kinds[kind]+=1
            self.cells[inst]=conn
            bits.update(b for p,b in all_pins(conn))
            if kind==RAM:
                self.rams.append(conn)
                drivers.update(conn['rd_out'])
                continue
            pins={p:x[0] for p,x in conn.items() if x}
            if kind in ('LOGIC0_X1','LOGIC1_X1'):
                self.ties[pins['Z']]=int(kind=='LOGIC1_X1')
                drivers.add(pins['Z'])
                continue
            if re.fullmatch(r'DFF_X\d+',kind):
                for pin in ('Q','QN'):
                    if pin in pins:
                        self.registers.append((pins[pin],pins['D'],int(pin=='QN'),pins['CK']))
                        drivers.add(pins[pin])
                continue
            if kind==ICG:
                self.gates.append(pins['GCK'])
                ins=['E','CK']
                outs={'GCK':'CK & E'}
            else:
                _,ins,outs=lib[kind]
            args=tuple(pins[k] for k in ins)
            for p,fn in outs.items():
                if p not in pins:
                    continue
                b=pins[p]
                assert b not in drivers
                drivers.add(b)
                graph.add(b,*args)
                expr=power_pe.gate_expression(fn,pins)
                assigns[b]=(kind,args,f' n[{b}]=({expr})&1')
        for p in self.inputs:
            drivers.update(self.ports[p])
        assert bits<=drivers,('unconnected pins',sorted(bits-drivers)[:12])
        assert bool(self.gates)==gated and self.registers and self.rams
        self.length=max(bits)+1
        self.func=[]
        schedule=[]
        try:
            order=list(graph.static_order())
        except CycleError as error:
            loops=set(error.args[1])
            blocked=set(assigns)
            while graph.is_active():
                ready=graph.get_ready()
                if not ready:
                    break
                blocked.difference_update(ready)
                graph.done(*ready)
            nodes=set(loops)
            if len(blocked)<24:
                nodes.update(blocked)
            examples={str(b):assigns[b][:2] for b in sorted(nodes) if b in assigns}
            names={k:v['bits'][:8] for k,v in self.d['netnames'].items() if nodes.intersection(v['bits'])}
            cells=[(name,self.d['cells'][name]['type'],p,b) for name,conn in self.cells.items()
                   for p,b in all_pins(conn) if b in nodes]
            sinks=set(x[1] for x in self.registers)|set(x[3] for x in self.registers)
            sinks.update(bit for ram in self.rams for p,bits in ram.items() if p!='rd_out' for bit in bits)
            sinks.update(bit for p,bits in self.ports.items() if p not in self.inputs for bit in bits)
            print(f'::notice title=Blocked::nodes={len(blocked)} sinks={len(sinks&blocked)} {str(examples)[:800]}',flush=True)
            print('::notice title=Nets::'+str(names)[:1000],flush=True)
            print('::notice title=Cells::'+str(cells)[:1600],flush=True)
            raise
        for b in order:
            if b not in assigns:
                continue
            kind,args,stmt=assigns[b]
            if kind==ICG:
                assert args[1] in self.clocks
                self.clocks.add(b)
            elif any(a in self.clocks for a in args):
                assert len(args)==1 and 'BUF' in kind,(kind,args)
                self.clocks.add(b)
            schedule.append(stmt)
        for i in range(0,len(schedule),3000):
            env={'__builtins__':{}}
            exec('def settle(n):\n'+'\n'.join(schedule[i:i+3000]),env)
            self.func.append(env['settle'])
        self.dst,self.src,inv,self.ck=np.asarray(self.registers,dtype=np.int64).T
        self.inv=inv.astype(np.uint8)
        assert set(self.ck)<=self.clocks
        assert all(r['clk'][0] in self.clocks for r in self.rams)
        self.nff=sum(v for k,v in kinds.items() if k.startswith('DFF_X'))
        print('NETLIST',top,len(self.cells),'cells',self.nff,'flops',len(self.gates),
              'gates',len(self.clocks),'clock nets',len(self.rams),'SRAMs',flush=True)

    def annotate(self,path,deltas,duty,ncycles):
        assert duty[self.clk]==ncycles
        n=0
        with path.open('w',newline='\n') as f:
            for inst,conn in [('@port',self.ports),*self.cells.items()]:
                assert not any(ch.isspace() for ch in inst)
                for pin,b in all_pins(conn):
                    if inst=='@port' and pin=='clk':
                        continue
                    act=deltas[b]/ncycles
                    high=duty[b]/ncycles
                    if b in self.clocks:
                        # Every enabled clock makes one full pulse.
                        act=2.*high
                        high*=.5
                    assert 0<=act<=2 and 0<=high<=1
                    f.write(f'{inst}\t{pin}\t{act:.10g}\t{high:.10g}\n')
                    n+=1
        return n

    def replay(self,case,ref,source,folder):
        vfile=OUT/f'{case}_{source}.vcd'
        n=bytearray(self.length)
        a=np.frombuffer(n,dtype=np.uint8)
        a[self.dst]=self.inv
        for b,x in self.ties.items():
            a[b]=x
        prev=a.copy()
        delta=np.zeros(self.length,dtype='i8')
        duty=np.zeros_like(delta)
        stores=[{} for _ in self.rams]
        pages=int(ref.get('pages',1))
        tokens=int(ref['tokens'])
        prefill=source=='prefill'
        # Snapshot before accepting these (one-based) KV pages. The long
        # interval includes eleven replacements, with both tails excluded.
        lo,hi=(4,15) if source=='sustained' else (2,3)
        commands=[]
        snapshots={}
        active=False
        count=reads=writes=kv=q=0
        out={}
        beat=[]
        starts=[]
        payload={k:bytearray() for k in ('q_in','k_in','v_in')}
        def get(p):
            return read(n,self.ports[p])
        for values in vcd(vfile):
            assert self.inputs<=values.keys(),self.inputs-values.keys()
            for pin in self.inputs:
                x=values[pin]
                for b in self.ports[pin]:
                    n[b]=x&1
                    x>>=1
            assert n[self.clk]==1
            for f in self.func:
                f(n)
            active=active or bool(get('start_valid' if prefill else 'kv_valid'))
            if active:
                assert not get('reset')
                if prefill and get('start_valid'):
                    assert get('start_ready') and len(out)==8*len(commands)
                    commands.append(count)
                    assert get('pages')==len(commands)
                if get('kv_valid') and get('kv_ready'):
                    if kv%256==0:
                        starts.append(count)
                        if not prefill and pages>=3 and len(starts) in (lo,hi):
                            snapshots[len(starts)]=(delta.copy(),duty.copy(),reads,writes)
                    kv+=1
                    for name in ('k_in','v_in'):
                        payload[name].extend(get(name).to_bytes(8,'little'))
                if get('q_valid') and get('q_ready'):
                    q+=1
                    payload['q_in'].extend(get('q_in').to_bytes(8,'little'))
                delta+=a^prev
                duty+=a
                count+=1
                if get('out_valid') and get('out_ready'):
                    if get('out_meta'):
                        assert not beat
                        beat=[get('out_m'),get('out_l')]
                    else:
                        x=get('out_u')
                        beat.extend((x>>(32*j))&0xffffffff for j in range(4))
                        if get('out_last'):
                            idx=get('out_index')+(8*(len(commands)-1) if prefill else 0)
                            assert len(beat)==130 and idx not in out
                            out[idx]=beat
                            beat=[]
            prev[:]=a
            data=np.where(a[self.ck],a[self.src]^self.inv,a[self.dst])
            pending=[]
            for ram,store in zip(self.rams,stores):
                ce=n[ram['ce_in'][0]]
                assert ce==n[ram['clk'][0]],('RAM gate',count)
                if not ce:
                    continue
                addr=read(n,ram['addr_in'])
                if n[ram['we_in'][0]]:
                    assert read(n,ram['w_mask_in'])==(1<<64)-1
                    store[addr]=a[ram['wd_in']]
                    writes+=int(active)
                else:
                    reads+=int(active)
                    if addr in store:
                        pending.append((ram['rd_out'],store[addr]))
            a[self.dst]=data
            for pins,data in pending:
                a[pins]=data
            if len(out)==tokens:
                break
        assert sorted(out)==list(range(tokens))
        raw=np.asarray([out[i] for i in range(tokens)],dtype='<u4').tobytes()
        digest=hashlib.sha256(raw).hexdigest()
        assert digest==ref['output_sha256'],(digest,ref['output_sha256'])
        assert count==int(ref[case+'_cycles']),(count,ref)
        assert (kv,q)==(pages*256,tokens*32),(kv,q)
        assert len(starts)==pages and starts[0]==int(prefill)
        if prefill:
            assert commands==list(map(int,ref['command_starts'].split()))
            for j in range(len(commands)):
                piece=raw[4160*j:4160*(j+1)]
                assert hashlib.sha256(piece).hexdigest()==ref[f'command{j+1}_output_sha256']
        payload_sha=hashlib.sha256(b''.join(payload.values())).hexdigest()
        if ref.get('input_sha256'):
            assert payload_sha==ref['input_sha256'],(payload_sha,ref['input_sha256'])
        if 'ram_reads' in ref:
            assert (reads,writes)==(int(ref['ram_reads']),int(ref['ram_writes']))
        if ref.get('kv_starts'):
            assert starts==[int(i) for i in re.findall(r'\d+',ref['kv_starts'])]
        print('VERIFIED',case,source,digest,'cycles',count,'page starts',starts,flush=True)
        def emit(label,dc,dt,cycles,rd,wr):
            assert sum(int(dt[r['clk'][0]]) for r in self.rams)==rd+wr
            n=self.annotate(folder/f'{label}.pins',dc,dt,cycles)
            return dict(case=case,source=source,label=label,cycles=cycles,reads=rd,writes=wr,pins=n,
                        cells=len(self.cells),flops=self.nff,clock_nets=len(self.clocks),
                        gates=len(self.gates),banks=len(self.rams),output_sha256=digest,
                        payload_sha256=payload_sha,vcd_sha256=hashlib.sha256(vfile.read_bytes()).hexdigest())
        rows=[emit(source,delta,duty,count,reads,writes)]
        if not prefill and pages>=3:
            d,h,r,w=snapshots[lo]
            dd,hh,rr,ww=snapshots[hi]
            rows.append(emit(source+'_middle',dd-d,hh-h,starts[hi-1]-starts[lo-1],rr-r,ww-w))
        return rows


def run(name,graph=None,sources=None):
    case=name.removeprefix('cg_')
    meta=json.loads((ROOT/f'experimental/asic/netlists/{name}.json').read_bytes())
    folder=OUT/'runs'/name
    folder.mkdir(parents=True,exist_ok=True)
    g=Routed(graph or folder/'routed.json',meta['top'])
    assert len(g.rams)==meta['macros']
    assert g.nff==meta['gated_dffs']+meta['direct_clock_dffs']
    assert len(g.gates)==meta['replicated_icgs']+meta['macros']
    f={'rolling2':'rtl_many','rolling':'rtl_pair','cached':'rtl'}.get(case,case+'_reference')
    with (OUT/(f+'.csv')).open() as file:
        refs={r['source']:r for r in csv.DictReader(file) if int(r['tokens'])==8}
    if case in ('paged_wave','paged_overlap','expanded_cache'):
        for extra in ('prefill','sustained'):
            with (OUT/f'{case}_{extra}_reference.csv').open() as file:
                refs[extra],=csv.DictReader(file)
        if not sources:
            sources=('baseline','reuse','prefill','sustained')
    rows=[]
    for s in sources or ('baseline','reuse'):
        rows.extend(g.replay(case,refs[s],s,folder))
    with (folder/'activity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print('ACTIVITY',row,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--graph',type=Path)
    ap.add_argument('--sources',nargs='+',choices=('baseline','reuse','prefill','sustained'))
    args=ap.parse_args()
    run(args.name,args.graph,args.sources)
