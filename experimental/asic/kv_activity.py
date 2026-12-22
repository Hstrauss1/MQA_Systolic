"""Convert only primary inputs from the two Icarus traces to OpenSTA activities."""
import argparse
from pathlib import Path
import re
from kv_map import BASE, TOPS

PORTS=dict(clk=1,start=1,reset=1,causal=1,decode=1,q_in=128,k_in=128,v_in=128)


def read(path):
    names={}
    levels={}
    samples=[]
    scope=[]
    tick=0
    prev_clock='0'
    times=[]
    lines=path.read_text().splitlines()
    assert re.search(r'\$timescale\s+1ps\s+\$end','\n'.join(lines[:16]))
    for line in lines:
        if line.startswith('$scope'):
            scope.append(line.split()[2])
        elif line.startswith('$upscope'):
            scope.pop()
        elif line.startswith('$var') and scope[-1:] == ['dut']:
            _,kind,width,key,port,*rest=line.split()
            if port in PORTS:
                assert int(width)==PORTS[port]
                names[key]=port
        elif line.startswith('#'):
            tick=int(line[1:])
        elif line.startswith(('b','0','1','x','z')):
            value,key=line[1:].split() if line.startswith('b') else (line[0],line[1:])
            if key not in names:
                continue
            port=names[key]
            levels[port]=value
            if port=='clk':
                if prev_clock=='0' and value=='1':
                    times.append(tick)
                    samples.append(dict(levels))
                prev_clock=value
    assert set(names.values())==set(PORTS)
    assert len(samples)>4 and all(b-a==12000 for a,b in zip(times,times[1:]))
    assert samples[3]['start']=='1' and samples[4]['reset']=='0'
    return samples[4:]


def make(top):
    source=BASE/(top+'-activity')
    samples=read(source/'ports.vcd')
    n=int((source/'cycles.txt').read_text())
    assert len(samples)==n,(len(samples),n)
    records=[]
    for port,width in PORTS.items():
        if port=='clk':
            continue
        values=[int(row[port],2) for row in samples]
        for j in range(width):
            bits=[(v>>j)&1 for v in values]
            # One periodic repeat of the measured active window, including
            # the last-to-first transition. Reset and start stay inactive.
            transitions=sum(b!=bits[i-1] for i,b in enumerate(bits))
            pin=port if width==1 else f'{port}[{j}]'
            records.append(f'@port\t{pin}\t{transitions/n:.12g}\t{sum(bits)/n:.12g}\n')
    assert len(records)==388
    out=BASE/'runs'/top
    out.mkdir(exist_ok=True,parents=True)
    (out/'primary.pins').write_text(''.join(records))
    print(f'{top}: {n} active clocks, {len(records)} primary inputs')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('top',choices=TOPS)
    make(parser.parse_args().top)
