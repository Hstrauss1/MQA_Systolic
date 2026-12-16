"""Separate no-bubble sensitivity. Preserve the primary trace files.

Q is installed during its predecessor's last step. First-key U reads are
suppressed, so output can drain during the next dot. W8 requires a reordered
output FIFO. Neither large design has physical timing validation.
"""
from functools import lru_cache

from cluster_dual import partition
from cluster_trace import (OUT, TAGS, D, II, Q, ROW, LAUNCH, CarryDram,
                           starts, window, direct, cold, pair_counts, inputs,
                           geometry, write, read)
from gap_wave import EXTRACT, divup


@lru_cache(None)
def turnover(w,size,qoff,ooff,reverse):
    """DMA offsets relative to the first and last active key boundaries.

    If the first old query's last key starts at t=0, service must begin at
    -head and completes at size*ii+tail. Reserve the two 4-row FIFOs in
    each direction until all consumers finish. O is FP16 on the channel
    after the state sink accepts 33 beats per query.
    """
    ii = II[w]
    first_q = {4:33,8:18}[w]
    assert first_q + D//w <= ii
    bus = CarryDram(512,row_bytes=ROW)
    def transfer(t,j,out):
        m = min(4,size-j)
        index = size-j-m if reverse and not out else j
        base = (ooff+512 if out else qoff)+index
        return bus.reserve(t,base*Q,m*Q,out)
    if qoff<0:
        head = 8-ii
    else:
        head = transfer(8,0,False)-first_q
        if size>4:
            complete = transfer(8,4,False)
            assert complete<=head+4*ii+first_q
    for j in range(0,size,4):
        m = min(4,size-j)
        if qoff>=0 and j+8<size:
            # Reuse input FIFO j only after its last row was installed.
            ready = head+(j+3)*ii+first_q+D//w
            need = head+(j+8)*ii+first_q
            complete = transfer(ready,j+8,False)
            assert complete<=need
        ready = head+(j+m)*ii+EXTRACT
        end = transfer(ready,j,True)
        if j+8<size:
            assert end<=head+(j+9)*ii  # before reuse by third O group
    assert bus.read_bytes==int(qoff>=0)*size*Q and bus.write_bytes==size*Q
    return head,end-size*ii-head


@lru_cache(None)
def final_tail(w,b0,b1,a0,a1):
    """Joint drain. Align two first completed rows, never wait on a Q load."""
    ii = II[w]
    assert b1<=b0<=b1+1 and 2*EXTRACT<=ii
    bus = CarryDram(512,row_bytes=ROW)
    # Relative to the first O header. Two rows of each lane share one
    # four-row FIFO. Defer a slot if its target FIFO is still occupied.
    occupied = [0,0]
    now = 0
    stalls = 0
    for j in range(0,b0,2):
        idx = j//2%2
        delta = max(0,occupied[idx]-now)
        stalls += delta
        now += delta
        count = min(2,b0-j)
        finished = now+(count-1)*ii+EXTRACT*(1+int(j+count<=b1))
        for size,addr in ((b0,a0),(b1,a1+512)):
            if j<size:
                occupied[idx] = bus.reserve(finished,(addr+j)*Q,min(2,size-j)*Q,True)
        now += count*ii
    assert bus.write_bytes==(b0+b1)*Q
    return max(occupied)-(b0-1)*ii,stalls


def dual_fused(n,w,b,events=None):
    """Prime broadcast 0 and 1 once. Prefetch each next source during RUN."""
    ii = II[w]
    q = partition(n,b,ii)
    sizes = b-b//2,b//2
    joint = all(lane and lane[-1][1]-lane[-1][0]==limit for lane,limit in zip(q,sizes))
    initial = cold(n)+LAUNCH+(D//w)*sum(bool(lane) for lane in q)
    for lane,limit in zip(q,sizes):
        if lane:
            a,h = lane[0]
            initial += window(w,h-a,a%8,-1,0)
            if h-a<limit and len(lane)>1:
                initial += window(w,limit-h+a,(lane[1][0]+h-a)%8,-1,0)
    pos = [0,0]
    stop = [len(lane)-int(joint) for lane in q]
    available = [0,0]
    bus = 0
    stalls = 0
    while pos!=stop:
        _,i = min((available[i]+q[i][pos[i]][0]*ii,i) for i in range(2) if pos[i]<stop[i])
        a,h = q[i][pos[i]]
        pos[i] += 1
        qoff = q[i][pos[i]][0]%8 if pos[i]<len(q[i]) else -1
        head,tail = turnover(w,h-a,qoff,a%8,False)
        launch = max(available[i],divup(max(0,bus+head-a*ii),ii)*ii)
        start = launch+a*ii-head
        assert start>=bus
        available[i] = launch+h*ii
        bus = available[i]+tail
        if events is not None:
            events.append((start,bus,i,a,h,launch))
    if joint:
        a,h = q[0][-1]
        x,y = q[1][-1]
        first = max(available[0]+(a+1)*ii,available[1]+(x+1)*ii,
                    divup(bus+8,ii)*ii)
        tail,stalls = final_tail(w,h-a,y-x,a%8,x%8)
        bus = first+(h-a-1)*ii+tail
        if events is not None:
            events.extend([(first-8,bus,0,a,h,first-(a+1)*ii),
                           (first-8,bus,1,x,y,first-(x+1)*ii)])
    kernel = max(sum(h for _,h in lane) for lane in q)*ii
    assert bus>=kernel
    return dict(dual=initial+bus,dual_init=initial,dual_kernel=kernel,
                dual_other=bus-kernel,dual_final_stalls=stalls)


def pair_fused(n,w,c,staging=True):
    p = direct(w,n,c,True,staging)
    ii = II[w]
    groups = starts(n,c)
    clocks = p['cycles']
    extra = 0
    for i,(a,b) in enumerate(groups):
        if i and (len(groups)-i)%2:
            continue
        pair = (len(groups)-i)%2==0
        size = b-a
        addr = (b+c-size if pair else b)%8 if i+1<len(groups) else -1
        old = window(w,size,addr,a%8,ii,reverse_q=pair)
        head,tail = turnover(w,size,addr,a%8,pair)
        lead = max(0,head-a*ii)
        if pair:
            # One less key slot. Preprime incoming stream while computing
            # the prefix. Its last C slots still admit the staged Q path.
            slack = a+1+c-int(i+2<len(groups) and p['staged']>0)*c
            tail = max(0,tail-slack*ii)
            clocks -= ii+LAUNCH+D//w
        elif addr>=0:
            # Leading singleton can change Q without a bubble too.
            clocks -= ii
        clocks += lead+tail-(old-size*ii)
        extra += lead+tail
    kernel = (p['slots']-p['pairs'])*ii
    assert clocks>=kernel+cold(n)
    return dict(paired=clocks,pair_kernel=kernel,exposed_turn=extra,
                pair_fused_slots=p['slots']-p['pairs'],pair_staged=p['staged'])


def main():
    original = {(int(r['lanes']),int(r['tokens'])):r for r in read(OUT/'trace_lengths.csv')
                if r['k']=='4'}
    lengths = []
    summary = []
    for w in II:
        geo = geometry(w,4)
        c,b = geo['columns'],geo['dual_columns']
        for r in inputs():
            n = r['tokens']
            prior = original[w,n]
            stats = pair_counts(n,c,4)
            # Prefix and wave now differ by base+1, so stage odd bases.
            parity = stats['wave']-stats['stage_rw']
            p = pair_fused(n,w,c)
            d = dual_fused(n,w,b)
            lengths.append(dict(**geo,**r,**p,**d,prior_pair=int(prior['paired']),
                prior_dual=int(prior['dual']),pair_no_staging=pair_fused(n,w,c,False)['paired'],
                pair_kv_rd64=64*(stats['pair_source']+stats['queue_reads']+parity),
                pair_kv_wr64=64*(n+stats['queue_writes']+parity),
                dual_kv_rd64=int(prior['dual_kv_rd64']),dual_kv_wr64=int(prior['dual_kv_wr64']),
                pair_stage_tokens=parity,power_headroom_pct=100*(d['dual']/p['paired']-1)))
        part = [r for r in lengths if r['lanes']==w]
        for t in TAGS:
            def total(field):
                return sum(r[t]*r[field] for r in part)
            count = sum(r[t] for r in part)
            count_fields = list(part[0])[list(part[0]).index('paired'):-1]
            values = {'sum_'+f:total(f) for f in count_fields}
            for case,pkey,dkey in [('fused','paired','dual'),
                    ('unfused','prior_pair','prior_dual'),
                    ('pair_only','paired','prior_dual'),
                    ('no_q_staging','pair_no_staging','dual'),
                    ('arithmetic_only','pair_kernel','dual_kernel')]:
                p,d = total(pkey),total(dkey)
                summary.append(dict(**geo,trace=t,requests=count,case=case,
                    pair_cycles=p,dual_cycles=d,pair_ms=p*5e-6/count,dual_ms=d*5e-6/count,
                    saved_pct=100*(1-p/d),power_headroom_pct=100*(d/p-1),
                    break_even_ns=5*d/p,wins=sum(r[t] for r in part if r[pkey]<r[dkey]),
                    **values))
            f = summary[-5]
            print(w,t,f['pair_ms'],f['dual_ms'],f['power_headroom_pct'],flush=True)
    write(OUT/'trace_fused_lengths.csv',lengths)
    write(OUT/'trace_fused_summary.csv',summary)


if __name__=='__main__':
    main()
