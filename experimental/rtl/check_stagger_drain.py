"""Isolate the synthesizable one-port controller from PE and DMA timing."""
import argparse
from pathlib import Path
import subprocess
import tempfile
from check_stagger import build, save, exchange, order, drain, OUT


def test(c,k,ii,lib):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        wrapper = work/'wrapper.sv'
        wrapper.write_text(f'module tb_case; tb_stagger_drain #(.C({c}),.K({k}),.II({ii})) test(); endmodule\n')
        command,env = build(work,lib,'tb_case',['stagger_drain.v','tb_stagger_drain.sv',str(wrapper)])
        proc = subprocess.run(command,cwd=work,env=env,text=True,capture_output=True,check=True)
    lines = iter(proc.stdout.splitlines())
    now = -k*ii
    for rank,(delay,j) in enumerate(order(c,k)):
        now = max(now,delay*ii)
        expected = ['R',str(rank),str(j),str(2*c-1-exchange(j,c,k)),str(now+k*ii)]
        actual = next(lines).split()
        assert actual==expected,(c,k,ii,actual,expected)
        now += 33
    assert next(lines).split()==['PASS',str(now)]
    assert now==drain(c,k,ii)
    print('PASS drain',c,k,ii,now,flush=True)
    return dict(positions=c,swap=k,interval=ii,unit=min(4,k),rows=c,
                normal_clocks=33*c,staggered_clocks=now,saved_clocks=33*c-now)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    args = parser.parse_args()
    cases = [(216,20,71),(354,20,115),(8,4,71),(8,4,115),
             (4,1,115),(8,1,71),(16,4,71),(24,4,71),(32,4,115)]
    rows = [test(*case,args.windows_library) for case in cases]
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'stagger_drain.csv',rows)
