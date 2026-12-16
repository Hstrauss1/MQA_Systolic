"""Count slots and data hazards when KV columns turn over one at a time."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/stationary'


def count(n, c):
    if n < 1 or c < 1:
        raise ValueError("Positive shape required")
    p = (n+c-1)//c
    packets = p*n - c*p*(p-1)//2
    serial = packets + p*(c-1)
    tail = n-(p-1)*c
    bubbles = c-tail if p > 1 else 0
    return packets, serial, packets+c-1+bubbles


def check_schedule(n,c):
    """Independent event check. No duplicate physical column or premature restore."""
    issued = {}
    reloads = {}
    finish = {}
    start = work = visits = 0
    for base in range(0,n,c):
        start = max(start, finish.get(base,0))
        for i in range(base,n):
            t = start+i-base
            if base:
                assert finish[i] <= t
            visits += 1
            for j in range(c):
                # The last valid consumer of a column replaces its own KV.
                # Masked suffixes only forward the incoming packet.
                key = base+j
                if key <= i:
                    if base:
                        assert reloads[key] < t+j
                    work += 1
                    if i == n-1 and key+c < n:
                        assert t+j not in issued
                        issued[t+j] = key+c
                        reloads[key+c] = t+j
            finish[i] = t+c
        start += n-base
    assert work == n*(n+1)//2
    assert sorted(issued.values())==list(range(c,n))
    packets, _, stagger = count(n,c)
    assert (visits,finish[n-1]) == (packets,stagger)


def main():
    with (ROOT/'results/real/lengths.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==4119
    result=[]
    for width,c,ii in [(4,329,115),(8,196,71)]:
        for name in ('code','conv','pooled'):
            visits=serial=stagger=work=total=live=0
            for row in rows:
                n = int(row['tokens'])
                freq = int(row[name]) if name!='pooled' else int(row['code'])+int(row['conv'])
                s,a,b = count(n,c)
                visits += s*freq
                serial += a*freq
                stagger += b*freq
                work += n*(n+1)//2*freq
                total += freq
                if max(0,n-c)*24832 <= 8*2**20:
                    live += freq
            assert total=={'code':8819,'conv':19366,'pooled':28185}[name]
            record = dict(trace=name,lanes=width,columns=c,requests=total,
                          visits=visits,serial_slots=serial,stagger_slots=stagger,
                          useful_updates=work,serial_occupancy=work/(c*serial),
                          stagger_occupancy=work/(c*stagger),saved_pct=100*(1-stagger/serial),
                          arithmetic_only_ms_200mhz=stagger*ii/total/200000,
                          fit_q_and_state_in_8mib=live)
            result.append(record)
            if name=='pooled':
                print(record)
    with (OUT/'overlap.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(result[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(result)


if __name__=='__main__':
    main()
