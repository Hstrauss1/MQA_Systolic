"""Compare SRAM and register implementations using identical linked stimuli."""
import argparse
import csv
from pathlib import Path
import tempfile

from check_icarus import HERE, run, standalone
from check_linked import CONFIGS, exercise


OUT = HERE.parents[1]/'results/sram'


def compile_sim(mode, work, lib, sram):
    bench = (HERE/'tb_linked_array.sv').read_text()
    param = '.GATED(GATED)'
    assert bench.count(param)==1
    bench = bench.replace(param, param+f',.SRAM({int(sram)})')
    tb = work/'tb.sv'
    tb.write_text(bench)
    top = 'tb_'+mode
    target = work/('macro.vvp' if sram else 'register.vvp')
    sources = (['sram_model.sv','payload_sram.v'] if sram else []) + [
        'fp32_math.v','fp32_exp.v','fp32_exp_pipe.v','attention_pe.v',
        'linked_pe.v','linked_array.v', str(tb)]
    if lib:
        vvp,env = standalone(lib.resolve(),work,target,top,sources)
    else:
        run('iverilog','-g2012','-s',top,'-o',target,*sources)
        vvp,env = 'vvp',None
    return [vvp,target],env


def check(mode, lib):
    rows = []
    w,heads,cols = CONFIGS[mode]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        macro,env = compile_sim(mode,work,lib,True)
        register,_ = compile_sim(mode,work,lib,False)
        cases = [(n,s,case,2*w) for n,case in
                 [(1,'single'),(cols,'random'),(cols+1,'tie'),(2*cols,'late'),(3*cols+2,'random')]
                 for s in (0,1)]
        cases.extend((cols+2,s,'random',port) for port in [w,2,1] for s in (0,1))
        for n,stall,case,port in cases:
            args = [f'+PORT={port}']
            actual,row = exercise(work,macro+args,env,mode,n,stall,case,port)
            ref,expected = exercise(work,register+args,env,mode,n,stall,case,port)
            assert actual == ref and row == expected, (mode,n,case,stall,port)
            rows.append(dict(**row,words_per_head=port,macro_count=(3 if w==4 else 4)*heads*(cols-1),
                             reads=row['slots']*96*heads*(cols-1),writes=row['slots']*96*heads*(cols-1)))
            print('PASS',mode,n,case,stall,port,row['cycles'],flush=True)
    return rows


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--windows-library',type=Path)
    cli.add_argument('--design',nargs='+',default=['l4','l8'],choices=['l4','l8','i4','i8'])
    args = cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    for mode in args.design:
        rows = check(mode,args.windows_library)
        with (OUT/(mode+'_checks.csv')).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
