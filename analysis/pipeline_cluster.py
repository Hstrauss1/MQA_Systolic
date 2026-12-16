"""Continuous bidirectional causal prefill. One shared relay per boundary.

Rows store the physical column-zero query, query slope, earliest slot,
direction (0, +1 or -1), width. Temporal order is increasing position on
a positive wave and decreasing position on a negative wave.
"""
from functools import lru_cache
from typing import NamedTuple

from cluster_trace import (II, D, H, KV, Q, SRAM, LOCAL, LAUNCH,
                           CAP, CTRL, MUX, CarryDram, ROW, costs, area, fit,
                           OUT, TAGS, cold, inputs, read, write)
from gap_wave import EXTRACT, window, divup
from cluster_fused import turnover


class Wave(NamedTuple):
    q: int
    step: int
    start: int
    direction: int
    width: int

    def query(self,j):
        return self.q+self.step*j

    def launch(self,j):
        return self.start+(j if self.direction==1 else self.width-1-j if self.direction==-1 else 0)

    def source_count(self):
        return 1+max(self.q,self.query(self.width-1))


def schedule(n,c):
    """Start shortest first. A singleton, a prefix, F/R pairs, then final F."""
    r = (n-1)%c+1
    if n==r:
        return [Wave(0,1,0,0,r)]
    waves = []
    if divup(n,c)%2:
        waves.append(Wave(0,1,0,0,r))
        base = r
        size = c
    else:
        base = 0
        size = r
    waves.append(Wave(base,1,base,0,size))
    first = 2*base+1
    for a in range(base+size,n-c,2*c):
        waves.append(Wave(a+2*c-2,-2,first,1,c))
        waves.append(Wave(a+1,2,first+a+c,-1,c))
        first += 2*a+2*c+1
    waves.append(Wave(n-1,-1,first,1,c))
    return waves


def source_offsets(waves):
    """Stage one slot early if overlapping sources would hit the same bank."""
    previous = None
    for w in waves:
        at = w.start
        if previous is not None:
            start,stop = previous
            if start<=at<stop and (at-start)%2==0:
                at -= 1
        assert at>=0
        previous = at,at+w.source_count()
        yield at


def counters(waves):
    source = stage = relay = swap_writes = 0
    for w,at in zip(waves,source_offsets(waves)):
        tokens = w.source_count()
        source += tokens
        if at<w.start:
            stage += tokens
        if w.direction:
            relay += (w.width-1)*tokens-abs(w.step)*w.width*(w.width-1)//2
            m = w.width//2
            # Incoming edge of each two-edge bucket. An even-width array
            # ends with one unpaired edge on its right.
            offsets = m*m if w.direction==1 or w.width%2 else m*(m-1)+1
            swap_writes += m*tokens-abs(w.step)*offsets
    return source,relay,stage,swap_writes


def budget(w,c,control=CTRL):
    _,_,link = costs(w)
    # 32*W bits for K and V. Choose link input direction and PE operand.
    # The two independently primed source streams each get one extra relay.
    return area(w,c,0,control)+(c+1)*link+2*32*w*MUX*c


def capacity(w,control=CTRL):
    c = fit(w,0,control)
    while budget(w,c,control)>CAP:
        c -= 1
    return c


def transfer(d,at,offset,slope,count,out):
    """One physically addressed request per row. Strides are never packed."""
    assert 1<=count<=4 and abs(slope)<=2
    for i in range(count):
        index = offset+i*slope+(65536 if out else 32768)
        done = d.reserve(at,index*Q,Q,out)
    return done


@lru_cache(None)
def initial(w,size,q,step):
    if size==0:
        return 0
    d = CarryDram(512,row_bytes=ROW)
    now = transfer(d,8,q,step,min(4,size),False)
    for j in range(0,size,4):
        end = now+min(4,size-j)*D//w
        if j+4<size:
            arrival = transfer(d,now,q+(j+4)*step,step,min(4,size-j-4),False)
            end = max(end,arrival)
        now = end
    assert d.read_bytes==size*Q
    return now


@lru_cache(None)
def diagonal(w,size,q,qs,o,os):
    """Rolling DMA lead and tail relative to first last-key start and last
    last-key completion. Two four-row FIFO slots in each direction.
    """
    ii = II[w]
    first = {4:33,8:18}[w]
    d = CarryDram(512,row_bytes=ROW)
    def send(t,j,out):
        offset,slope = (o,os) if out else (q,qs)
        return transfer(d,t,offset+j*slope,slope,min(4,size-j),out)
    lead = send(8,0,False)-first
    if size>4:
        ready = send(8,4,False)
        assert ready<=lead+4*ii+first
    for j in range(0,size,4):
        if j+8<size:
            start = lead+(j+3)*ii+first+D//w
            ready = send(start,j+8,False)
            assert ready<=lead+(j+8)*ii+first
        old_done = lead+(j+min(4,size-j))*ii+EXTRACT
        end = send(old_done,j,True)
        if j+8<size:
            assert end<=lead+(j+9)*ii
    assert d.read_bytes==d.write_bytes==size*Q
    return lead,end-lead-size*ii


def run(n,w,c,trace=None):
    waves = schedule(n,c)
    source,relay,stage,swap_writes = counters(waves)
    ii = II[w]
    first = waves[0]
    fill = cold(n)
    startup = fill+initial(w,first.width,0,1)+LAUNCH+D//w
    if len(waves)>1 and first.width<c:
        new = waves[1]
        startup += initial(w,c-first.width,new.query(first.width)%8,new.step)
    # Each diagonal can use all otherwise idle DMA cycles up to the next
    # one. If two windows collide, hold the machine before the next turn.
    bus = delay = 0
    for old,new in zip(waves,waves[1:]):
        sign = -1 if new.direction<0 else 1
        j = c-1 if sign<0 else 0
        size = old.width
        offset = old.launch(j)+old.query(j)
        assert offset+1==new.launch(j) or (new.direction==0 and offset+size==new.start)
        lead,tail = diagonal(w,size,new.query(j)%8,sign*new.step,
                             old.query(j)%8,sign*old.step)
        wait = max(0,bus+lead-offset*ii-delay)
        delay += wait
        begin = offset*ii+delay-lead
        assert begin>=bus
        bus = (offset+size)*ii+delay+tail
        if trace is not None:
            trace.append((begin,bus,wait,offset,size))
    final = waves[-1]
    steps = final.start+n
    if len(waves)==1:
        # Single prefix releases O diagonally, last row after EXTRACT clocks.
        tail = turnover(w,n,-1,0,False)[1]
    else:
        tail = window(w,c,-1,(n-c)%8,0,reverse_o=True)
    clocks = max(steps*ii+delay,bus)+tail
    assert clocks==steps*ii+delay+tail
    cycles = startup+clocks
    useful = n*(n+1)//2
    assert c*steps>=useful and n*KV<=SRAM and 2*D//w<=ii
    assert (source+n)*KV<=LOCAL*cycles and n*(2*Q+KV)<=512*cycles
    return dict(cycles=cycles,slots=steps,cold=fill,startup=startup,wait=delay,
                tail=tail,source=source,relay=relay,stage=stage,waves=len(waves),
                swap_writes=swap_writes,swap_kv_wr64=64*(n+swap_writes+stage),
                active_head_keys=H*useful,unused_column_keys=c*steps-useful,
                kv_rd64=64*(source+relay+stage),kv_wr64=64*(n+relay+stage),
                dram_bytes=n*(2*Q+KV),scratch_bytes=(source+n)*KV)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fused = {(int(r['lanes']),int(r['tokens'])):r for r in read(OUT/'trace_fused_lengths.csv')}
    rows = []
    for w in II:
        c = capacity(w)
        for r in inputs():
            n = r['tokens']
            old = fused[w,n]
            p = run(n,w,c)
            dual = int(old['dual'])
            rows.append(dict(lanes=w,columns=c,dual_columns=fit(w,0),**r,**p,
                        dual=dual,dual_kernel=int(old['dual_kernel']),
                        dual_kv_rd64=int(old['dual_kv_rd64']),dual_kv_wr64=int(old['dual_kv_wr64']),
                        paired=int(old['paired']),power_headroom_pct=100*(dual/p['cycles']-1)))
    write(OUT/'pipeline_lengths.csv',rows)
    result = []
    for w in II:
        c = capacity(w)
        data = [r for r in rows if r['lanes']==w]
        for tag in TAGS:
            def total(f):
                return sum(r[tag]*r[f] for r in data)
            n = sum(r[tag] for r in data)
            d,p = total('dual'),total('cycles')
            metrics = list(data[0])[list(data[0]).index('cycles'):-1]
            counts = {'sum_'+f:total(f) for f in metrics}
            record = dict(trace=tag,requests=n,lanes=w,columns=c,dual_columns=fit(w,0),
                area_mm2=budget(w,c)/1e9,free_um2_per_col=(CAP-budget(w,c))/c/1000,
                pipeline_ms=p*5e-6/n,dual_ms=d*5e-6/n,paired_ms=total('paired')*5e-6/n,
                saved_pct=100*(1-p/d),power_headroom_pct=100*(d/p-1),break_even_ns=5*d/p,
                wins=sum(r[tag] for r in data if r['cycles']<r['dual']),
                clocks_per_slot=(d-p)/total('slots'),**counts)
            result.append(record)
            print(tag,w,c,record['pipeline_ms'],record['dual_ms'],record['saved_pct'],flush=True)
    write(OUT/'pipeline_summary.csv',result)


if __name__=='__main__':
    main()
