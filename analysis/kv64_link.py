"""Replay actual input request edges on a shared feeder. No RTL backpressure claim."""
import argparse
import csv
from math import ceil
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'kv_stationary'
TOPS=('kvphy','kvbase')


def capture(top,lib):
    with tempfile.TemporaryDirectory() as tmp:
        command=[sys.executable,'-B',str(ROOT/f'experimental/rtl/check_{top}.py'),'--vcd-dir',tmp]
        if lib:
            command.extend(['--windows-library',str(lib)])
        subprocess.run(command,check=True)
        vcd=(Path(tmp)/'ports.vcd').read_text()
        cycles=int((Path(tmp)/'cycles.txt').read_text())
    ids,levels={},{}
    rows=[]
    for line in vcd.splitlines():
        if line.startswith('$var'):
            name=line.split()[4]
            if name in ('clk','start','q_en','load','out_valid'):
                ids[line.split()[3]]=name
        elif line.startswith('#'):
            before=levels.copy()
        elif line.startswith(('b','0','1','x','z')):
            bits,key=line[1:].split() if line.startswith('b') else (line[0],line[1:])
            if key in ids:
                levels[ids[key]]=bits
                if ids[key]=='clk' and bits=='1':
                    rows.append(before)
    assert len(rows)==cycles+4 and rows[3]['start']=='1'
    demand=[]
    for r in rows[4:]:
        assert r['start']=='0'
        q=int(r['q_en'],2).bit_count()*(4 if top=='kvphy' else 16)
        kv=32*int(r['load'],2)
        demand.append((q,kv))
    assert sum(kv for q,kv in demand)==2048
    assert sum(q for q,kv in demand)==(3072 if top=='kvphy' else 2048)
    assert sum(int(r['out_valid']) for r in rows[4:])==128
    return demand


def service(trace,bw,limit):
    # Optimistic full knowledge of the ordered input stream. Each enabled
    # edge consumes its demand, future data may be prefetched into a FIFO
    # after that edge. Any uncovered demand adds virtual wait slots. The
    # FIFO limit excludes the data being assembled for the current edge.
    t=stock=0
    for q,kv in trace:
        needed=q+kv
        extra=max(1,ceil((needed-stock)/bw))
        t+=extra
        stock=min(limit,stock+extra*bw-needed)
        assert 0<=stock<=limit
    assert t>=max(len(trace),ceil(sum(q+k for q,k in trace)/bw))
    return t


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--windows-library',type=Path)
    args=parser.parse_args()
    traces=[capture(top,args.windows_library) for top in TOPS]
    rows=[]
    for bw in (1,2,4,8,12,16,24,32,48):
        for limit in (0,64,512,8192):
            a,b=[service(t,bw,limit) for t in traces]
            rows.append(dict(input_bytes_per_clock=bw,prefetch_bytes=limit,
                             array_clocks=a,tiled_clocks=b,array_over_tiled_speed=b/a))
            if limit in (0,512):
                print(bw,limit,a,b,round(b/a,4))
    with (OUT/'shared_link.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
