"""Off-chip bytes for fixed-width array replay and a fused tiled schedule.

Inputs are a histogram of Azure lengths, without text. Compare explicit
storage budgets and an optimally selected persistent KV prefix in the
tiled schedule. No power or throughput inference from these bytes.
"""
from collections import Counter
import csv
import hashlib
from functools import lru_cache

from kv64_projection import OUT, D, IO, ACC, score_slots

TRACE = OUT.parent/'real'/'lengths.csv'
H=4
PAIR=2*D*IO
Q=D*IO
STATE=(D+2)*ACC


def histogram():
    raw=TRACE.read_text(encoding='ascii')
    assert hashlib.sha256(raw.encode()).hexdigest()=='b2511229251cae5494ded378f4df371cce4ea7d940ba882d9feca8f24520ad3d'
    counts=Counter()
    for row in csv.DictReader(raw.splitlines()):
        counts[int(row['tokens'])]+=int(row['code'])+int(row['conv'])
    assert sum(counts.values())==28185
    return counts


def tail(rows,b,kept):
    # Right-align tiles: e.g. 10 causal rows in tiles of four consume
    # prefixes of length 2,6,10. Ignore prefix elements already kept.
    alive=max(0,rows-kept)
    n=(alive+b-1)//b
    return n*alive-b*n*(n-1)//2


@lru_cache(maxsize=None)
def tiled(t,c,budget):
    # One shared KV streaming tile and an optional pinned prefix. Active
    # Q and accumulator tiles occupy the remainder. All heads can share
    # the cached prefix. Enumerate group sizes, query tile and implied
    # maximum cached prefix. Overestimating required streaming space in
    # the all-resident case is avoided explicitly.
    best=None
    for g in (1,2,4):
        if budget>=t*PAIR+g*(Q+STATE):
            return t*PAIR+2*t*H*Q,t*PAIR
        maxq=min(t,(budget-c*PAIR)//(g*(Q+STATE)))
        for b in range(1,maxq+1):
            kept=min(t,(budget-c*PAIR-b*g*(Q+STATE))//PAIR)
            reads=kept+(H//g)*tail(t,b,kept)
            best=min(best,reads) if best is not None else reads
    assert best is not None and best>=t
    return best*PAIR+2*t*H*Q, best*PAIR


def original(t,c,budget):
    # Favor the array with only useful payload for its score buffers.
    # Both engines exclude interface wires, compute, control and tags.
    p=t//c
    assert p*c==t
    used=H*(c*PAIR+score_slots(c,t)*ACC)
    fit=(budget-used)//(H*STATE)
    assert fit>=0
    spill=2*H*STATE*tail(t-c,c,fit)
    active=c*p*(p+1)//2
    return t*PAIR+H*(active+t)*Q+spill,spill,active


def compare(counts,c,kib):
    budget=kib*1024
    # Constructive control: C simultaneous query positions across H heads
    # and one C-pair KV staging tile. This fits even at the smallest budget.
    simple_bytes=c*(H*(Q+STATE)+PAIR)
    assert budget>=simple_bytes
    a=b=ak=bk=spill=single=adv=equal=worse=unique=queries=0
    for n,freq in counts.items():
        t=((n+c-1)//c)*c
        ours,extra,issued=original(t,c,budget)
        control,kv=tiled(t,c,budget)
        lower=t*(PAIR+2*H*Q)
        assert lower<=min(ours,control)
        simple=t*2*H*Q+issued*PAIR
        assert control<=simple<=ours-extra
        assert ours-extra-simple==(H*Q-PAIR)*(issued-t)
        unique+=t*freq
        queries+=issued*freq
        a+=ours*freq
        b+=control*freq
        ak+=t*PAIR*freq
        bk+=kv*freq
        spill+=extra*freq
        single+=lower*freq
        adv+=freq*(ours<control)
        equal+=freq*(ours==control)
        worse+=freq*(ours>control)
    return dict(heads=H,cols=c,scratch_kib=kib,requests=sum(counts.values()),
                tokens=sum(n*f for n,f in counts.items()),padded_tokens=unique,
                issued_queries_per_head=queries,array_kv_bytes=ak,tiled_kv_bytes=bk,
                array_spill_bytes=spill,array_bytes=a,tiled_bytes=b,compulsory_bytes=single,
                array_if_no_spill=a-spill,simple_control_storage=simple_bytes,
                simple_control_bytes=unique*2*H*Q+queries*PAIR,
                no_spill_over_tiled=(a-spill)/b,
                array_fewer_bytes=adv,equal_bytes=equal,array_more_bytes=worse,
                tiled_kv_over_array=bk/ak,array_total_over_tiled=a/b)


if __name__=='__main__':
    for t in range(1,70):
        for b in range(1,19):
            for kept in range(t+1):
                assert tail(t,b,kept)==sum(max(0,k-kept) for k in range(t,0,-b))
    counts=histogram()
    rows=[]
    for c in (8,16,32):
        for kib in (128,512,1024,4096):
            row=compare(counts,c,kib)
            rows.append(row)
            print(c,kib,round(row['tiled_kv_over_array'],3),
                  round(row['array_total_over_tiled'],3),row['array_fewer_bytes'],row['equal_bytes'])
    with (OUT/'traffic.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
