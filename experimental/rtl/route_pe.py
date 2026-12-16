"""Place and route one PE at a time and audit final nextpnr reports."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'results/route'
TOPS={'serial':'block_serial_pe','block':'block_attention_pe',
      'serialram':'block_sram_serial','memory':'block_sram_pe'}
NAMES=[kind+str(w) for w in (4,8) for kind in TOPS]


def inputs(name):
    kind=name[:-1]
    top=TOPS[kind]
    files=['fp32_math','fp32_exp','fp32_exp_pipe','attention_pe',top]
    define=''
    if kind in ('memory','serialram'):
        files.append('fpga_bank')
    if name.endswith('8'):
        top='route_wide'
        files.append(top)
        define={'serial':'-DSERIAL ','serialram':'-DSRAM_SERIAL ',
                'memory':'-DSRAM_TOP ','block':''}[kind]
    return top,define,['experimental/rtl/'+s+'.v' for s in files]


def commands(name,prefix):
    def tool(name):
        if prefix:
            return ['node',str(HERE/'portable_tool.cjs'),str(prefix.resolve()),name]
        return [name]
    top,define,files=inputs(name)
    stem='results/route/'+name
    # Keep ABC scratch files to avoid cleanup failures in the WASI distribution.
    script=(f'read_verilog {define}{" ".join(files)}; synth_ecp5 -top {top} -run :map_luts; '
            'check -latchonly -assert; techmap -map +/lattice/latches_map.v; '
            f'abc9 -nocleanup -W 300; clean; synth_ecp5 -top {top} -run map_cells: '
            f'-json {stem}.json; check -assert; stat')
    synth=tool('yosys')+['-Q','-T','-q','-l',stem+'.log','-p',script]
    pnr=tool('nextpnr-ecp5')+['--85k','--package','CABGA756','--speed','8','--freq','25',
          '--seed','7','--timing-allow-fail','--json',stem+'.json','--textcfg',stem+'.config',
          '--report',stem+'-report.json','--log',stem+'-pnr.log']
    return synth,pnr


def run(name,prefix):
    OUT.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,MQA_WASI_WORK=str(OUT/(name+'_tmp')))
    for cmd,stage in zip(commands(name,prefix),('synth','pnr')):
        print(name,stage,flush=True)
        path=OUT/f'{name}-{stage}.stdout'
        with path.open('wb') as f:
            rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc:
            raise RuntimeError(path.read_text(errors='replace')[-1800:])
    print(measure(name),flush=True)


def measure(name):
    log=(OUT/f'{name}-pnr.log').read_text()
    if not ('Routing complete.' in log and 'Program finished normally.' in log):
        raise ValueError('Incomplete route '+name)
    data=json.loads((OUT/f'{name}-report.json').read_bytes())
    [f]=data['fmax'].values()
    mhz=f['achieved']
    target=f['constraint']
    util=data['utilization']
    assert all(d['used']<=d['available'] for d in util.values())
    lanes=int(name[-1])
    n=2048
    ticks=n*{4:115,8:71}[lanes]+128
    if not name.startswith('serial'):
        ticks+=131+139*((n-1)//32)
    cfg=OUT/f'{name}.config'
    assert cfg.stat().st_size>100000
    row=dict(design=name,lanes=lanes,seed=7,goal_mhz=target,achieved_mhz=mhz,
             meets_goal=int(mhz>=target),cycles_2048=ticks,row_ms_at_estimated_fmax=ticks/(1000*mhz))
    for resource in ('TRELLIS_COMB','TRELLIS_FF','MULT18X18D','DP16KD','TRELLIS_IO','TRELLIS_RAMW'):
        row[resource]=util[resource]['used']
    row['config_sha256']=sha256(cfg.read_bytes()).hexdigest()
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('designs',nargs='*',help=', '.join(NAMES))
    p.add_argument('--portable',type=Path,help='Parent folder of synth/ and pnr/ YoWASP installs')
    p.add_argument('--audit',action='store_true',help='Rebuild the summary from completed reports')
    args=p.parse_args()
    if not args.audit:
        for design in args.designs or NAMES:
            if design not in NAMES:
                p.error('Unexpected design '+design)
            run(design,args.portable)
    else:
        rows=[measure(name) for name in args.designs or NAMES]
        with (OUT/'summary.csv').open('w',newline='') as handle:
            w=csv.DictWriter(handle,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        for row in rows:
            print(row)
