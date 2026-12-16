"""Two independently scheduled broadcast groups, one shared DRAM and IO path."""
from functools import lru_cache

from gap_wave import (CAP, ROOT, read, write, OUT, TRACE, II, H, D, ROW, Q, EXTRACT,
                      CarryDram, cold, divup, starts, window)


def width(w):
    pe=H*round(float(read(ROOT/f'results/sram/s{w}_estimate.csv')[0]['area_um2'])*1000)
    kv=round(float(read(ROOT/f'results/linked/kv{w}_estimate.csv')[0]['area_um2'])*1000)
    b=(CAP-4*kv)//(2*pe)
    return b,(2*b*pe+4*kv)/1e9


@lru_cache(None)
def last_window(w,b,first,second):
    """At a common finish, collect two rows per slot. Two batches of four
    rows hold the current and previous pair of two-row transfers.
    """
    ii=II[w]
    assert 2*EXTRACT<=ii
    d=CarryDram(512,row_bytes=ROW)
    now=8
    def send(at,j):
        count=min(2,b-j)
        d.reserve(at,(first+j)*Q,count*Q,True)
        return d.reserve(at,(second+j+512)*Q,count*Q,True)
    for j in range(0,b,2):
        end=now+min(2,b-j)*ii
        if j:
            end=max(end,send(now,j-2))
        now=end
    now=send(now,j)
    assert d.write_bytes==2*b*Q
    return now


def assignments(n,b,ii):
    """Assign adjacent blocks to opposite lanes. Keep the earlier endings
    about one block apart. Bring only the final two diagonals together.
    """
    groups=starts(n,b)
    lanes=[[],[]]
    work=[0,0]
    if len(groups)%2:
        lanes[1].append(groups[0])
        work[1]=groups[0][1]
        groups=groups[1:]
    for j in range(0,len(groups),2):
        a,z=groups[j:j+2]
        target=0 if j+2==len(groups) else b+divup(360,ii)
        def score(pair):
            delta=work[1]+pair[1][1]-work[0]-pair[0][1]
            return abs(delta-target)
        pair=min(((a,z),(z,a)),key=score)
        for i in range(2):
            lanes[i].append(pair[i])
            work[i]+=pair[i][1]
    return lanes


def dual(n,w,b,trace=None):
    ii=II[w]
    assert 2*D//w<=ii
    lanes=assignments(n,b,ii)
    assert sorted(lanes[0]+lanes[1])==starts(n,b)
    # Initial fill. Any extras in a partial first block can already
    # contain the corresponding rows of the next block.
    fill=cold(n)
    for lane in lanes:
        if not lane:
            continue
        lo,hi=lane[0]
        fill+=window(w,hi-lo,lo%8,-1,0)
        if hi-lo<b and len(lane)>1:
            fill+=window(w,b-hi+lo,(lane[1][0]+hi-lo)%8,-1,0)
    # Launch each source at most once per slot. Reserve the first and
    # second 128/W cycles for their KV loads. Use one full slot per prime.
    end=[0,0]
    bus=0
    todo=[(i,j) for i in range(2) for j in range(len(lanes[i]))]
    joint=all(lane and lane[-1][1]-lane[-1][0]==b for lane in lanes)
    if joint:
        todo=[(i,j) for i,j in todo if j<len(lanes[i])-1]
    while todo:
        def ready(task):
            i,j=task
            lo,hi=lanes[i][j]
            return end[i]+1+lo+1
        # Candidate must be the next unissued block of its lane.
        i,j=min((next(t for t in todo if t[0]==k) for k in {s for s,_ in todo}),key=ready)
        todo.remove((i,j))
        lo,hi=lanes[i][j]
        qaddr=lanes[i][j+1][0]%8 if j+1<len(lanes[i]) else -1
        start=max(bus,ready((i,j)))
        span=window(w,hi-lo,qaddr,lo%8,ii)
        # Pad the initial DMA prologue by one extra slot so its end can
        # be aligned with the slot grid of the other group.
        end[i]=bus=start+1+divup(span,ii)
        if trace is not None:
            trace.append((start,bus,i,lo,hi))
    if joint:
        a,z=(lane[-1] for lane in lanes)
        start=max(bus,end[0]+a[0]+2,end[1]+z[0]+2)
        bus=start+divup(last_window(w,b,a[0]%8,z[0]%8),ii)
        if trace is not None:
            trace.append((start,bus,2,a[0],a[1]))
            trace.append((start,bus,2,z[0],z[1]))
    lower=max(n,divup(sum(range(n,0,-b)),2))
    assert bus>=lower
    return fill+bus*ii,lower*ii


if __name__=='__main__':
    rows=read(OUT/'lengths.csv')
    values=[]
    for w in II:
        b,a=width(w)
        for r in rows:
            if int(r['lanes'])!=w:
                continue
            t=int(r['tokens'])
            cycles,lower=dual(t,w,b)
            values.append(dict(tokens=t,lanes=w,half_cols=b,area_mm2=a,
                               code=r['code'],conv=r['conv'],dual=cycles,
                               lower=lower,paired=r['paired'],cache=r['cache']))
    write(OUT/'dual.csv',values)
    for tag in ('code','conv'):
        for w in II:
            part=[r for r in values if r['lanes']==w]
            def mean(field):
                return sum(int(r[tag])*int(r[field]) for r in part)*5e-6/sum(int(r[tag]) for r in part)
            print(tag,w,[round(mean(f),6) for f in ('dual','lower','paired','cache')])
