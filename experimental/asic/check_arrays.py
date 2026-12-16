"""Run the exact two ASIC configurations at the RTL level on identical real inputs."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
RTL=ROOT/'experimental/rtl'
OUT=ROOT/'results/asic'
sys.path.insert(0,str(RTL))
from check_cached import build, state, check_numeric, PE, pack
import numpy as np


def bench(work,lib,design):
    # Original linked test was for registers. Select its identical SRAM interface.
    dual=design in ('rolling','paired')
    many=design in ('rolling2','paired2')
    template='tb_cached_pair' if dual else f'tb_{design}_array'
    if many:
        template='tb_cached_many'
    src=(RTL/(template+'.sv')).read_text()
    if design=='rolling':
        src='`define ROLL_CHECK\n'+src
    if design=='rolling2':
        src='`define ROLL_MANY\n'+src
    if design=='linked':
        src=src.replace('.GATED(GATED)) dut','.GATED(GATED),.SRAM(1)) dut')
        params='.W(4),.H(1),.C(2)'
        inputs=['payload_sram.v','linked_pe.v','linked_array.v']
        assert '.SRAM(1)) dut' in src
    elif many:
        params='.W(4),.H(1),.C(2),.N(8),.F(4)'
        inputs=['cached_store.v','cached_pe.v']
        inputs+=['cached_many_roll.v'] if design=='rolling2' else ['cached_pair.v','cached_many.v']
    elif dual:
        params='.W(4),.H(1),.C(4),.N(8),.F(4),.S(1)'
        inputs=['cached_store.v','cached_pe.v','cached_roll.v' if design=='rolling' else 'cached_pair.v']
    else:
        params='.W(4),.H(1),.C(2),.N(8),.F(4)'
        inputs=['cached_store.v','cached_pe.v','cached_array.v']
    src=src.replace('always #5 clk','always #3 clk').replace('always #2.5 clk','always #3 clk')
    ports={'linked':'clk reset start_valid qk_valid uv_valid u_ready done_ready load load_addr k_in v_in inject first remaining q_in u_in m_in l_in',
           'cached':'clk reset start_valid n_tokens kv_valid k_in v_in q_valid q_in out_ready'}['cached' if dual or many else design]
    refs=','.join('test.dut.'+p for p in ports.split())
    src+=f'\nmodule tb_asic; {template} #({params}) test();\n'
    src+=f'initial begin $dumpfile("{design}.vcd"); $dumpvars(0,{refs}); end\nendmodule\n'
    path=work/(design+'.sv')
    path.write_text(src)
    return build(work,lib,'tb_asic',['sram_model.sv',*PE,*inputs,str(path)])


def execute(design,work,cmd,env,q,k,v):
    n=len(q)
    stream='linked' if design=='linked' else 'cached'
    with (work/(stream+'.in')).open('w') as f:
        if design=='linked':
            print(n,0,file=f)
            for i in range(n):
                for j in range(0,128,4):
                    print(*(pack(x[i,j:j+4]) for x in (k,v,q)),file=f)
        else:
            print(1,file=f)
            print(n,0,0,file=f)
            for j,l in zip(k.reshape(-1,4),v.reshape(-1,4)):
                print(pack(j),pack(l),file=f)
            for t in q.reshape(-1,4):
                print(pack(t),file=f)
    if design in ('rolling2','paired2'):
        from check_cached_many import write_plan
        write_plan(work/'plan.in',2,[(n,)],design=='rolling2')
    res=subprocess.run(cmd,cwd=work,env=env,timeout=240,check=True,capture_output=True,text=True)
    if 'PASS' not in res.stdout:
        raise RuntimeError(res.stdout)
    states={}
    cycles=0
    for text in (work/(stream+'.out')).read_text().splitlines():
        words=text.split()
        if not words:
            continue
        if words[0]=='R':
            i=2 if design=='linked' else 1
            states[int(words[i])]=state(words[i+1:],1,4)
        if words[0]=='T':
            cycles+=int(words[2])+int(words[3]) if design=='linked' else int(words[1])
    steps=sum(range(n,0,-2))
    tiles=(n+1)//2
    expected=(steps+tiles)*115+32*n if design=='linked' else 97*n+steps*115+tiles
    expected={'rolling':1863,'paired':1667,'rolling2':2849,'paired2':2818}.get(design,expected)
    assert cycles==expected,(design,cycles,expected)
    actual=np.stack([states[i] for i in range(n)])
    raw,norm=check_numeric(actual,q[:,None],k,v,4)
    return actual,cycles,norm


def main(lib,dual=False,many=False):
    OUT.mkdir(exist_ok=True,parents=True)
    by_input={}
    designs=('rolling2','paired2') if many else ('rolling','paired') if dual else ('linked','cached')
    for name in designs:
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            cmd,env=bench(work,lib,name)
            for label in ('baseline','reuse'):
                with np.load(OUT.parent/'activations/source'/(label+'.npz')) as tensors:
                    q,k,v=tensors['q'][0],tensors['k'],tensors['v']
                for n in ([8] if dual or many else range(1,9)):
                    anchor=2048-n
                    actual,cycles,error=execute(name,work,cmd,env,q[anchor:],k[anchor:],v[anchor:])
                    row=by_input.setdefault((label,n),dict(source=label,window_start=anchor,tokens=n,head=0))
                    row[name+'_cycles']=cycles
                    row[name+'_error']=error
                    sig=hashlib.sha256(actual.tobytes()).hexdigest()
                    assert row.setdefault('output_sha256',sig)==sig
                    if n==8:
                        (OUT/f'{name}_{label}.vcd').write_bytes((work/(name+'.vcd')).read_bytes())
            print(name,'passed',flush=True)
    with (OUT/('rtl_many.csv' if many else 'rtl_pair.csv' if dual else 'rtl.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(by_input.values()))))
        w.writeheader()
        w.writerows(by_input.values())
    print(len(by_input),'paired inputs bit-identical')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--windows-library',type=Path)
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--pair',action='store_true')
    group.add_argument('--many',action='store_true')
    args=cli.parse_args()
    main(args.windows_library,args.pair,args.many)
