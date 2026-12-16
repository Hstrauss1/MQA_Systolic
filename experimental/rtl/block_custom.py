"""Run one custom, unmasked row in the integrated block attention RTL.

Import this module with experimental/rtl on sys.path. All inputs are rounded
to binary16 before replay. The caller chooses the real, unmasked keys.
"""
from pathlib import Path
import subprocess
import tempfile

from block_sim import FILES, OUT, run, standalone, stream
from block_audit import reference
from check_long_accuracy import software
import numpy as np


def replay(q,k,v,lanes=4,lib=None,*,serial=False):
    """Return normalized[128], raw[130], cycles and the merged block states.

    For the matched serial wrapper, states is empty. The baseline emits no
    intermediate results. Both variants include the scalar output drain.
    """
    if lanes not in (4,8):
        raise ValueError('lanes must be 4 or 8')
    q,k,v=[np.asarray(t,dtype='<f2') for t in (q,k,v)]
    n=len(k)
    if not n or q.shape!=(128,) or k.shape!=(n,128) or v.shape!=k.shape:
        raise ValueError('Expected q[128], k[N,128], v[N,128] with at least one key')
    if not all(np.isfinite(t).all() for t in (q,k,v)):
        raise ValueError('Nonfinite binary16 input')
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        target=work/'test.vvp'
        top=f'tb_serial_c{lanes}' if serial else f'tb_block_c{lanes}'
        files=(FILES[:-2]+['block_serial_pe.v','tb_block_serial_pe.sv']) if serial else FILES
        if lib:
            exe,env=standalone(Path(lib).resolve(),work,target,top,files)
        else:
            run('iverilog','-g2012','-s',top,'-o',target,*files)
            exe,env='vvp',None
        with (work/'block.in').open('w',encoding='ascii',newline='\n') as f:
            f.write(f'{n} 0 1 0\n')
            f.write(q.tobytes()[::-1].hex()+'\n')
            for kk,vv in zip(k,v):
                f.write(kk.tobytes()[::-1].hex()+' '+vv.tobytes()[::-1].hex()+'\n')
        subprocess.run([exe,target],cwd=work,env=env,timeout=1800,check=True)
        lines=[s.split() for s in (work/'block.out').read_text().splitlines()]
    blocks=0 if serial else (n+31)//32
    if ''.join(line[0] for line in lines)!='B'*blocks+'OT':
        raise ValueError('Unexpected block trace')
    words=np.array([[int(word,16) for word in line[2:]] for line in lines[:-1]],dtype='u4')
    if serial:
        np.testing.assert_array_equal(words[-1],software(q,k,v,lanes)[0][-1,1:].view('u4'))
    else:
        np.testing.assert_array_equal(words[:-1],reference(q,k,v,lanes,32).view('u4'))
        np.testing.assert_array_equal(words[-1],words[-2])
    cycles=int(lines[-1][1])
    extra=0 if serial else 131+139*(blocks-1)
    if cycles != n*{4:115,8:71}[lanes]+extra+128:
        raise ValueError('Unexpected cycle count')
    raw=words[-1].view('f4')
    return dict(raw=raw,normalized=raw[2:].astype('f8') / float(raw[1]),
                cycles=cycles,states=words[:-1].view('f4'))


if __name__=='__main__':
    import argparse
    import csv
    parser=argparse.ArgumentParser(description='Short paired serial and block wrapper tests')
    parser.add_argument('--windows-library', type=Path)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for width in (4,8):
        for length in (1,32,33,65):
            q,k,v=stream('normal',length)
            serial=replay(q,k,v,width,args.windows_library,serial=True)
            merged=replay(q,k,v,width,args.windows_library)
            if length<=32:
                np.testing.assert_array_equal(serial['raw'].view('u4'),merged['raw'].view('u4'))
            rows.append(dict(lanes=width,keys=length,serial_cycles=serial['cycles'],
                             block_cycles=merged['cycles'],extra=merged['cycles']-serial['cycles'],
                             serial_mismatches=0,block_mismatches=0))
    with (OUT/'paired_cycles.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('PASS',len(rows),'paired serial/block trials')
