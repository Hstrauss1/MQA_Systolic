"""Exercise the exact activity reader on a synthetic, single-bank test circuit.

Run after platform_files.py with the pinned openroad executable on PATH.
The one-net SPEF and pulse counts test API behavior only.
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SPEF="""*SPEF "ieee 1481-1999"
*DESIGN "flow_probe"
*DATE "December 2026"
*VENDOR "test"
*PROGRAM "probe"
*VERSION "1"
*DESIGN_FLOW "PIN_CAP NONE"
*DIVIDER /
*DELIMITER :
*BUS_DELIMITER []
*T_UNIT 1 NS
*C_UNIT 1 PF
*R_UNIT 1 OHM
*L_UNIT 1 HENRY

*D_NET gck 0.001
*CONN
*I gate:GCK O
*I buffer:A I
*CAP
1 gate:GCK 0.0005
2 buffer:A 0.0005
*RES
1 gate:GCK buffer:A 1.0
*END
"""


def prepare(work):
    folder=work/'results/asic/runs/smoke'
    folder.mkdir(parents=True)
    scripts=work/'experimental/asic'
    scripts.mkdir(parents=True)
    for name in ('page_annotate.tcl','constraints.sdc'):
        shutil.copyfile(HERE/name,scripts/name)
    for name in ('lib','lef'):
        shutil.copytree(ROOT/'results/asic/platform'/name,work/'results/asic/platform'/name)
    text=(HERE/'probe.v').read_text().replace('  fakeram45_32x64 bank (.clk(clk)',
        '  wire gck, bck;\n  CLKGATE_X1 gate (.CK(clk), .E(ce), .GCK(gck));\n'
        '  BUF_X4 buffer (.A(gck), .Z(bck));\n  fakeram45_32x64 bank (.clk(bck)')
    text=text.replace('.CK(clk), .D(rd[','.CK(bck), .D(rd[')
    assert text.count('.CK(bck)')==8 and text.count('.GCK(gck)')==1
    (folder/'routed.v').write_text(text,newline='\n')
    (folder/'routed.spef').write_text(SPEF,newline='\n')
    clocks=['gate/GCK','buffer/A','buffer/Z','bank/clk',*(f'r{i}/CK' for i in range(8))]
    for src,v,activity in [('off',0,0),('on',2,0),('read',2,1)]:
        with (folder/f'{src}.pins').open('w',newline='\n') as f:
            for path in clocks:
                print(*path.split('/'),v,v/4,sep='\t',file=f)
            print('@port','data[0]',0.1,0.5,sep='\t',file=f)
            print('bank','wd_in[0]',0.1,0.5,sep='\t',file=f)
            for name,pin in [('bank','rd_out[0]'),('@port','rd[0]'),('r0','D')]:
                print(name,pin,activity,0.5,sep='\t',file=f)


def check(logs):
    results={}
    for k,log in logs.items():
        power=re.search(r'(?m)^PAGE_POWER (.+)$',log)[1].split()
        assert power[:2]==['17','0'],power
        row=tuple(map(float,re.search(r'(?m)^PAGE_MACRO (.+)$',log)[1].split()))
        assert len(row)==4
        results[k]=row
        print(k,'RAM internal and switching (W)',*row[:2])
    for bridge in (0,1):
        assert results[bridge,'on'][0]>results[bridge,'off'][0]+4e-4
    assert results[0,'read'][1]==results[0,'on'][1]==0
    assert results[1,'read'][1]>results[1,'on'][1]+5e-7
    print('PASS SRAM output arc sensitivity and gated clock response')


def run():
    with tempfile.TemporaryDirectory(prefix='mqa-power-') as tmp:
        work=Path(tmp)
        prepare(work)
        logs={}
        for bridge in (0,1):
            for src in ('off','on','read'):
                env=dict(os.environ,ASIC_CASE='smoke',ASIC_TOP='flow_probe',
                         ASIC_LABEL=src,ASIC_RAM_BRIDGE=str(bridge))
                logs[bridge,src]=subprocess.check_output(
                    ['openroad','-threads','1','-no_init','-no_splash','-exit',
                     'experimental/asic/page_annotate.tcl'],env=env,cwd=work,text=True)
        check(logs)


if __name__=='__main__':
    run()
