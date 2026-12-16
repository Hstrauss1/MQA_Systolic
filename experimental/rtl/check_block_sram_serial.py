"""Run cycle-by-cycle register/SRAM serial comparison at four and eight lanes."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from check_icarus import run, standalone
from map_combined_sram import PE, DIR, save


def check(width,lib):
    top=f'tb_sserial{width}'
    sources=['sram_model.sv']+[f'{name}.v' for name in PE.split()]+[
             'block_serial_pe.v','block_sram_serial.v','tb_block_sram_serial.sv']
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        target=work/'serial.vvp'
        if lib:
            vvp,env=standalone(lib.resolve(),work,target,top,sources)
        else:
            run('iverilog','-g2012','-s',top,'-o',target,*sources)
            vvp,env='vvp',None
        result=subprocess.run([vvp,target],cwd=work,env=env,text=True,capture_output=True,timeout=300)
        print(result.stdout, result.stderr, flush=True)
        result.check_returncode()
        (DIR/f'serial{width}_check.log').write_text(result.stdout)
    lines=[r.split() for r in result.stdout.splitlines()]
    rows=[r for r in lines if r[0]=='ROW']
    assert len(rows)==6
    [summary]=[r for r in lines if r[0]=='PASS']
    w,n,updates,emits,skips,collisions=map(int,summary[1:])
    assert w==width and n==136 and emits==657 and updates*w==n*128
    assert skips>0 and collisions>0
    return dict(lanes=w,keys=n,vector_beats=updates,scalar_outputs=emits,
                stalled_output_cycles=skips,simultaneous_write_and_consume=collisions)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--windows-library',type=Path)
    args=cli.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    save('serial_checks.csv',[check(w,args.windows_library) for w in (4,8)])
