"""Matched FCFS memory replay with explicit backpressure on both schedules.

Two four-row FIFOs each direction. Calendar = (low, high, period, phase).
Rate changes are exogenous in absolute cycles, even during a DMA or stall.
Each window begins with a closed row and an eight-cycle direction allowance.
"""
import argparse
from functools import lru_cache
from typing import NamedTuple

from cluster_dual import partition
from pipeline_cluster import (H, ROW, Q, D, EXTRACT, LAUNCH, KV, LOCAL, II, OUT,
                              TAGS, capacity, fit, inputs, schedule, transfer,
                              divup, write, read)
from variable_dram import VariableDram
from carry_dram import CarryDram


class Calendar(NamedTuple):
    low: int
    high: int
    period: int = 2
    phase: int = 0

    def shifted(self,t):
        if self.low==self.high:
            return self
        return self._replace(phase=(self.phase+t)%self.period)

    def bus(self,cap=512):
        low,high = min(cap,self.low),min(cap,self.high)
        if low==high:
            return CarryDram(low,row_bytes=ROW)
        return VariableDram(self.period,self.phase,low=low,high=high,row_bytes=ROW)


@lru_cache(2048)
def initial(cal,w,size,q,step):
    """Conservative two-slot Q prefill identical to baseline at 512 B/c."""
    bus = cal.bus()
    now = transfer(bus,8,q,step,min(4,size),False)
    for j in range(0,size,4):
        end = now+min(4,size-j)*D//w
        if j+4<size:
            ready = transfer(bus,now,q+(j+4)*step,step,min(4,size-j-4),False)
            end = max(end,ready)
        now = end
    assert bus.read_bytes==Q*size
    return now


@lru_cache(4096)
def lead(low,w,size,q,qs):
    # Issue early enough even if the entire first Q DMA sees contention.
    if qs==0:
        return 8-II[w]
    bus = Calendar(low,low).bus()
    return transfer(bus,8,q,qs,min(4,size),False)-{4:33,8:18}[w]


@lru_cache(8192)
def service(cal,w,size,q,qs,o,os):
    """Clock stretching holds a whole slot before any batch missing its
    incoming Q or space for its outgoing O. No queued work is discarded.
    """
    bus = cal.bus()
    ii = II[w]
    first = {4:33,8:18}[w]
    start = lead(cal.low,w,size,q,qs)
    def issue(t,j,out):
        base,k = (o,os) if out else (q,qs)
        return transfer(bus,t,base+j*k,k,min(4,size-j),out)
    incoming = [0,0]
    outgoing = [0,0]
    if qs:
        incoming[0] = issue(8,0,False)
        if size>4:
            incoming[1] = issue(8,4,False)
    delay = 0
    for j in range(0,size,4):
        slot = (j//4)%2
        now = start+delay+j*ii
        ready = max(incoming[slot]-first if qs else now,outgoing[slot]-ii)
        pause = divup(max(0,ready-now),ii)*ii
        delay += pause
        now += pause
        assert (not qs or now+first>=incoming[slot]) and now+ii>=outgoing[slot]
        if qs and j+8<size:
            free = now+3*ii+first+D//w
            incoming[slot] = issue(free,j+8,False)
        end = now+min(4,size-j)*ii
        outgoing[slot] = issue(end+EXTRACT,j,True)
    assert bus.write_bytes==size*Q and bus.read_bytes==int(bool(qs))*size*Q
    return delay,max(outgoing)-end


@lru_cache(1024)
def drain(cal,c,o):
    bus = cal.bus()
    now = 8
    def send(t,j):
        m = min(4,c-j)
        # Match the baseline's order inside descending four-row groups.
        return transfer(bus,t,o-j-m+1,1,m,True)
    for j in range(0,c,4):
        done = now+min(4,c-j)*EXTRACT
        if j:
            done = max(done,send(now,j-4))
        now = done
    end = send(now,j)
    assert bus.write_bytes==c*Q
    return end


@lru_cache(2048)
def joint_drain(cal,w,b0,b1,a0,a1):
    bus = cal.bus()
    ii = II[w]
    slots = [0,0]
    now = 0
    for j in range(0,b0,2):
        idx = (j//2)%2
        now = max(now,slots[idx])
        count = min(2,b0-j)
        release = now+(count-1)*ii+EXTRACT*(1+int(j+count<=b1))
        for sz,base in ((b0,a0),(b1,a1+512)):
            if j<sz:
                slots[idx] = transfer(bus,release,base+j,1,min(2,sz-j),True)
        now += count*ii
    assert bus.write_bytes==(b0+b1)*Q
    return max(slots)


@lru_cache(None)
def lanes(n,w,b):
    return partition(n,b,II[w])


@lru_cache(None)
def pattern(n,c):
    return schedule(n,c)


def replay(n,w,c,b,cal):
    ii = II[w]
    cold = cal.bus(LOCAL).reserve(0,0,n*KV,False)
    waves = pattern(n,c)
    size = waves[0].width
    init = cold+initial(cal.shifted(cold),w,size,0,1)
    if len(waves)>1 and size<c:
        init += initial(cal.shifted(init),w,c-size,waves[1].query(size)%8,waves[1].step)
    init += LAUNCH+D//w
    delay = miss = 0
    bus = init
    for old,new in zip(waves,waves[1:]):
        s = -1 if new.direction<0 else 1
        j = c-1 if s<0 else 0
        size = old.width
        q,qs = new.query(j)%8,new.step*s
        o,os = old.query(j)%8,old.step*s
        t = init+(old.launch(j)+old.query(j))*ii+delay
        ahead = lead(cal.low,w,size,q,qs)
        delta = max(0,bus+ahead-t)
        stall,tail = service(cal.shifted(t+delta-ahead),w,size,q,qs,o,os)
        delay += delta+stall
        miss += stall
        bus = t+delta+size*ii+stall+tail
    finish = init+(waves[-1].start+n)*ii+delay
    if len(waves)>1:
        finish = max(finish,bus)
        result = finish+drain(cal.shifted(finish),c,(n-1)%8)
    else:
        stall,tail = service(cal.shifted(init+ii-8),w,n,0,0,0,1)
        result = finish+stall+tail
        miss += stall

    groups = lanes(n,w,b)
    widths = (b-b//2,b//2)
    init2 = cold
    for lane,limit in zip(groups,widths):
        if lane:
            lo,hi = lane[0]
            init2 += initial(cal.shifted(init2),w,hi-lo,lo%8,1)
            if hi-lo<limit and len(lane)>1:
                init2 += initial(cal.shifted(init2),w,limit-hi+lo,(lane[1][0]+hi-lo)%8,1)
    init2 += LAUNCH+D//w*sum(bool(lane) for lane in groups)
    joint = all(lane and lane[-1][1]-lane[-1][0]==width for lane,width in zip(groups,widths))
    stop = [len(lane)-int(joint) for lane in groups]
    pos = [0,0]
    free = [0,0]
    bus = miss2 = 0
    while pos!=stop:
        _,i = min((free[i]+groups[i][pos[i]][0]*ii,i) for i in range(2) if pos[i]<stop[i])
        lo,hi = groups[i][pos[i]]
        pos[i] += 1
        q,qs = (groups[i][pos[i]][0]%8,1) if pos[i]<len(groups[i]) else (0,0)
        ahead = lead(cal.low,w,hi-lo,q,qs)
        launch = max(free[i],divup(max(0,bus+ahead-lo*ii),ii)*ii)
        start = launch+lo*ii-ahead
        assert start>=bus
        stall,tail = service(cal.shifted(init2+start),w,hi-lo,q,qs,lo%8,1)
        free[i] = launch+hi*ii+stall
        bus = free[i]+tail
        miss2 += stall
    if joint:
        a,h = groups[0][-1]
        x,y = groups[1][-1]
        first = max(free[0]+(a+1)*ii,free[1]+(x+1)*ii,divup(bus+8,ii)*ii)
        bus = first+joint_drain(cal.shifted(init2+first),w,h-a,y-x,a%8,x%8)
    d = init2+bus
    assert min(d,result)*cal.high>=n*(2*Q+KV)
    return dict(pipeline=result,dual=d,stall=miss,dual_stall=miss2)


def sampled(k):
    """Midpoint stratification on each empirical CDF. Carry exact strata sizes."""
    counts = {}
    for tag in ('code','conv'):
        values = [r['tokens'] for r in inputs() for _ in range(r[tag])]
        points = [j*len(values)//k for j in range(k+1)]
        for a,b in zip(points,points[1:]):
            n = values[(a+b)//2]
            row = counts.setdefault(n,dict(tokens=n,code=0,conv=0,pooled=0))
            row[tag] += b-a
            row['pooled'] += b-a
    return list(counts.values())


def main(variable=False):
    reference = {(int(r['lanes']),int(r['tokens'])):r for r in read(OUT/'pipeline_lengths.csv')}
    summary = []
    details = []
    workload = sampled(48) if variable else inputs()
    if variable:
        configs = [Calendar(512,512),Calendar(128,128),Calendar(320,320)]
        configs += [Calendar(128,512,p,phase) for p in (512,8192,65536) for phase in (0,p//2)]
    else:
        configs = [Calendar(b,b) for b in (512,448,384,320,256,224,192,160,128,96,64)]
    for w in II:
        c,b = capacity(w),fit(w,0)
        for cal in configs:
            geo = dict(lanes=w,columns=c,dual_columns=b,**cal._asdict(),lengths=len(workload))
            part = []
            for r in workload:
                n = r['tokens']
                result = replay(n,w,c,b,cal)
                if cal.low==cal.high==512:
                    ref = reference[w,n]
                    assert (result['pipeline'],result['dual'])==(int(ref['cycles']),int(ref['dual'])),(n,w,result)
                part.append(dict(**r,**result))
            if variable:
                details.extend(dict(**geo,**r) for r in part)
            for t in TAGS:
                count = sum(r[t] for r in part)
                def total(key):
                    return sum(r[t]*r[key] for r in part)
                p,d = total('pipeline'),total('dual')
                summary.append(dict(**geo,trace=t,weight=count,pipeline_ms=p*5e-6/count,
                    dual_ms=d*5e-6/count,saved_pct=100*(1-p/d),power_headroom_pct=100*(d/p-1),
                    pipeline_cycles=p,dual_cycles=d,stall=total('stall'),dual_stall=total('dual_stall'),
                    wins=sum(r[t] for r in part if r['pipeline']<r['dual'])))
            print(w,cal,round(summary[-1]['saved_pct'],4),flush=True)
        lanes.cache_clear()
        pattern.cache_clear()
    write(OUT/('pipeline_variable.csv' if variable else 'pipeline_bandwidth.csv'),summary)
    if variable:
        write(OUT/'pipeline_variable_sample.csv',details)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--variable',action='store_true')
    main(cli.parse_args().variable)
