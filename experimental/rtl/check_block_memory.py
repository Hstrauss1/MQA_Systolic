"""Compare synchronous memory to the audited block PE on every transfer and update."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from block_sim import FILES, OUT, run, standalone, stream
from block_audit import reference


def main(lib,real):
    files=FILES+['sram_model.sv','block_sram_pe.v','tb_block_memory.sv']
    rows=[]
    OUT.mkdir(parents=True,exist_ok=True)
    for w in (4,8):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            target=work/'test.vvp'
            top=f'tb_mem{w}'
            if lib:
                exe,env=standalone(lib.resolve(),work,target,top,files)
            else:
                run('iverilog','-g2012','-s',top,'-o',target,*files)
                exe,env='vvp',None
            cases=[('normal',1,1,2),('equal_logits',32,0,1),('late_max_stalls',33,1,2),
                   ('normal',65,0,2),('normal',129,1,2)]
            if real:
                cases += [('baseline',512,0,1),('reuse',512,1,1),
                          ('baseline',2048,0,1),('reuse',2048,0,1)]
            for name,n,stalls,count in cases:
                if name in ('baseline','reuse'):
                    with np.load(OUT.parent/'activations/source'/f'{name}.npz') as src:
                        q,k,v=src['q'][:,n-1],src['k'][:n],src['v'][:n]
                        s=q.astype('f8')@k.astype('f8').T/np.sqrt(128.)
                        q=q[np.argmax(np.exp(s-s.max(axis=1,keepdims=True)).sum(axis=1))]
                else:
                    q,k,v=stream(name,n)
                with (work/'block.in').open('w',encoding='ascii',newline='\n') as f:
                    f.write(f'{n} {stalls} {count} {stalls}\n')
                    for _ in range(count):
                        f.write(q.tobytes()[::-1].hex()+'\n')
                        for kk,vv in zip(k,v):
                            f.write(kk.tobytes()[::-1].hex()+' '+vv.tobytes()[::-1].hex()+'\n')
                subprocess.run([exe,target],cwd=work,env=env,check=True,timeout=900)
                lines=[line.split() for line in (work/'block.out').read_text().splitlines()]
                expect=reference(q,k,v,w,32).view('u4')
                raw=np.array([[int(x,16) for x in a[2:]] for a in lines if a[0]!='T'],dtype='u4')
                np.testing.assert_array_equal(raw,np.tile(np.vstack([expect,expect[-1]]),(count,1)))
                cycles=[int(a[1]) for a in lines if a[0]=='T']
                assert len(cycles)==count
                if not stalls:
                    assert all(t==n*{4:115,8:71}[w]+131+139*((n-1)//32)+128 for t in cycles)
                rows.append(dict(lanes=w,fixture=name,keys=n,stalls=stalls,reset_in_merge=stalls,
                                 rows=count,observed_cycles=sum(cycles),excess_vs_register=0,
                                 word_mismatches=0))
                with (OUT/'memory.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    parser.add_argument('--real',action='store_true')
    args=parser.parse_args()
    main(args.windows_library,args.real)
