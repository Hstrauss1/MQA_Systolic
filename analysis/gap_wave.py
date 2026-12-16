"""Finite-service model for overlapping query turnover with causal attention.

The measured PE intervals come from the connected SRAM design. No claim of
mapped timing for the new modes. Each request starts with a cold KV scratch.
"""
from functools import lru_cache

from carry_dram import CarryDram
from experiment_width import ROOT, read, write
from real_attention import KV, Q, ROW, SRAM, H, D, LOCAL, STATE, PORT, divup
from real_trace import DEST as TRACE

OUT=ROOT/'results/gap'
II={4:115,8:71}
CAP=580_000_000_000  # thousandths of a square micron
LAUNCH=14
EXTRACT=divup(STATE,PORT)


def designs(w):
    src=ROOT/'results'
    pe=round(float(read(src/f'sram/s{w}_estimate.csv')[0]['area_um2'])*1000)*H
    kv=round(float(read(src/f'linked/kv{w}_estimate.csv')[0]['area_um2'])*1000)
    # One link store between adjacent query columns. Two dedicated prefix
    # stores, plus two sources for the second stream. All PEs retain state.
    choices={'cached':((CAP-2*kv)//pe,pe,2*kv),
             'paired':((CAP-3*kv)//(pe+kv),pe+kv,3*kv),
             'ring':(CAP//(pe+kv),pe+kv,0)}
    return {k:(c,(c*unit+extra)/1e9) for k,(c,unit,extra) in choices.items()}


def cold(n):
    # Same throttled scratch path and timing used in real_attention.py.
    assert n*KV<=SRAM
    d=CarryDram(LOCAL,row_bytes=ROW)
    return d.reserve(0,0,n*KV,False)


def exchange(j,size,k):
    """Swap adjacent k-query ranges, leaving the last incomplete pair alone."""
    if k and j<size//(2*k)*(2*k):
        return j-k if j//k%2 else j+k
    return j


@lru_cache(None)
def window(w,size,qoffset,ooffset,step,reverse_q=False,reverse_o=False,skew=0):
    """Load Q and/or extract O through 4-row DMA batches and two FIFO slots.

    Offsets in query rows modulo eight. -1 means no such stream.
    At a diagonal, step=II, O precedes Q on the same PE. At a synchronized
    boundary, step=0, extract O on PE j while loading Q on j-1. Return
    clocks including closed-page setup and the final drain. Streams are
    fetched in physical four-row bursts with optional reversal.
    """
    assert size>0 and (qoffset>=0 or ooffset>=0)
    assert not step or step==II[w]
    iq,oq=qoffset>=0,ooffset>=0
    qstep=D//w
    assert not step or qstep+EXTRACT<=step
    d=CarryDram(512,row_bytes=ROW)
    qbase=qoffset*Q
    obase=64*ROW+ooffset*Q
    # A previous phase may have ended with a write. Close the row and
    # conservatively pay a bus turn into the first transfer.
    def dma(at,first,is_output):
        count=min(4,size-first)
        base=obase if is_output else qbase
        if not is_output and skew:
            assert skew%4==0 and reverse_q
            first=exchange(first,size,skew)
        if (reverse_o if is_output else reverse_q):
            first=size-first-count
        return d.reserve(at,base+first*Q,count*Q,is_output)
    start=dma(8,0,False) if iq else 8
    now=start
    prev=None
    for j in range(0,size,4):
        count=min(4,size-j)
        if step:
            work=count*step
        elif iq and oq:
            work=count*max(EXTRACT,qstep)+qstep
        else:
            work=count*(qstep if iq else EXTRACT)
        end=now+work
        # Prefetch the next Q batch into the other input FIFO and drain
        # the previous O batch while processing this one.
        if iq and j+count<size:
            end=max(end,dma(now,j+count,False))
        if oq and prev is not None:
            end=max(end,dma(now,prev,True))
        if step and count==4:
            assert end==now+work, 'rolling service missed its deadline'
        prev=j
        now=end
    if oq:
        now=dma(now,prev,True)
    assert d.read_bytes==iq*size*Q and d.write_bytes==oq*size*Q
    return now


@lru_cache(None)
def staggered(w,c,ooffset,k):
    """Drain early, unchanged, late rows in contiguous four-query DMAs.

    Times relative to simultaneous completion. No new Q follows this batch.
    Keep stepping neighbor stores when an early column has retired.
    """
    assert k%4==0 and 0<k<=c//2
    transfers=[]
    for j in range(0,c,4):
        count=min(4,c-j)
        index=exchange(j,c,k)
        assert exchange(j+count-1,c,k)==index+count-1
        transfers.append(((j-index)*II[w],c-index-count,count))
    shift=k*II[w]
    d=CarryDram(512,row_bytes=ROW)
    now=8
    for release,first,count in sorted(transfers):
        ready=max(now,release+shift)+count*EXTRACT
        now=max(ready,d.last_completion)
        d.reserve(now,(ooffset+first)*Q,count*Q,True)
    assert d.write_bytes==c*Q
    return d.last_completion-shift


def starts(n,c):
    first=(n-1)%c+1
    return [(max(0,hi-c),hi) for hi in range(first,n+1,c)]


@lru_cache(None)
def staged(w,c,qoffset,ooffset):
    """Stage next Q block during the last c slots of a descending wave.

    One 8 KiB query per slot. Data reaches the scratch 40 cycles after
    bus service. Include a fixed lead for the first turn, open and latency.
    """
    d=CarryDram(LOCAL,row_bytes=ROW)
    ii=II[w]
    lead=d.turn_cycles+d.open_cycles+d.latency
    for j in range(c):
        addr=(qoffset+j)*Q
        first=lead+j*ii+D//w
        need_open=not j or addr%ROW==0
        at=first-d.latency-d.open_cycles*need_open
        assert at>=d.bus_free and at>=d.turn_cycles
        end=d.reserve(at,addr,Q,False)
        assert end==first+Q//LOCAL and end<=lead+(j+1)*ii
    assert d.read_bytes==c*Q
    # Read old O from PE j while loading new Q into PE j-1. The last
    # input row needs 32 extra cycles after the output stream.
    assert Q//LOCAL<=EXTRACT
    return lead+window(w,c,-1,ooffset,0,reverse_o=True)+Q//LOCAL


def direct(w,n,c,paired=False,prefetch=False,skew=0):
    """Alternate an ascending broadcast block and a reverse query wave.

    Slots are global. The second stream is delayed one extra slot for
    per-column Q replacement. The old O DMA is drained before the next
    group starts. For an odd block count, make the first block a singleton.
    """
    ii=II[w]
    groups=starts(n,c)
    steps=sum(hi for lo,hi in groups)
    initial=groups[0][1]
    clocks=cold(n)+window(w,initial,0,-1,0)
    pair_count=0
    compute=0
    staged_count=0
    for i,(lo,hi) in enumerate(groups):
        width=hi-lo
        # A pair ends with an even number of remaining blocks. A single
        # broadcast block can release each query on its own diagonal.
        reverse=paired and (len(groups)-i)%2==1 and i>0
        launch=LAUNCH+D//w
        clocks+=launch
        if reverse:
            # First wave key arrives one slot after column zero finishes
            # its prior query. The previous branch accounted for this skew.
            compute+=hi*ii
            clocks+=hi*ii
            pair_count+=1
            if i+1<len(groups) and prefetch and n*KV+c*Q<=SRAM:
                # The first wave may end its Q/O turnover early. The last
                # c slots after that point require only the second source.
                assert hi>=c and hi-groups[i-1][1]==c
                clocks+=staged(w,c,hi%8,lo%8)
                staged_count+=1
            elif i+1<len(groups):
                clocks+=window(w,c,hi%8,lo%8,0,reverse_o=True)
            elif skew and n>=2*c:
                clocks+=staggered(w,c,lo%8,skew)
            else:
                clocks+=window(w,c,-1,lo%8,0,reverse_o=True)
            continue
        # Last query in this block completes 'width-1' slots after first.
        # Charge full IO waits outside the fixed-rate rolling window.
        if i+1==len(groups):
            span=window(w,width,-1,lo%8,ii)
            clocks+=(lo+1)*ii+span-ii
            compute+=hi*ii
            continue
        next_reverse=paired and (len(groups)-i)%2==0
        # When width<c, prefill the unused positions of the next block.
        # In the paired case those additional queries are the LOW end of
        # the second block. The first 'width' positions load in reverse.
        if width<c:
            spare=hi if next_reverse else hi+width
            clocks+=window(w,c-width,spare%8,-1,0,reverse_q=next_reverse)
        new=hi+c-width if next_reverse else hi
        swap=skew if next_reverse and i+2==len(groups) and width==c else 0
        span=window(w,width,new%8,lo%8,ii,reverse_q=next_reverse,skew=swap)
        if next_reverse:
            # Column j retires at lo+1+j, and restarts at lo+2+j.
            # The rolling interval overlaps the incoming wave. Charge
            # prologue and epilogue of the DMA in full, outside compute.
            clocks+=(lo+2)*ii+span-width*ii
            compute+=(lo+2)*ii
        else:
            # All columns start next prefix together after the last load.
            clocks+=(lo+1)*ii+span
            compute+=hi*ii
    assert compute==ii*(steps-sum((b-a)-2 for a,b in groups[-2::-2] if paired))
    return dict(cycles=clocks,slots=compute//ii,overhead=clocks-compute,staged=staged_count,
                pairs=pair_count,bytes=n*(2*Q+KV))


def ring(w,n,c):
    """Keep a C-query group circulating until every required prefix is done.

    Roll KV updates one column per slot. Only complete query-group epochs
    are used. The last group can leave invalid slots. To simplify arbitration
    the initial query load and final output drain of a group use non-overlap
    DMA windows at the same slots where the incoming and outgoing rows meet.
    """
    ii=II[w]
    groups=divup(n,c)
    # Bulk IO for each group is streamed in step with the loading/retiring
    # slots. Any DMA prologue and epilogue delays pause the ring.
    clocks=cold(n)+D//w
    offsets=0
    for i in range(groups):
        lo=i*c
        count=min(c,n-lo)
        # The first input window has no output. Later injection overlaps
        # retirement of the preceding group. If the final group is short,
        # the rest of the preceding output drains during the padding.
        if not i:
            offsets+=window(w,count,0,-1,ii)-count*ii
        else:
            offsets+=window(w,count,lo%8,(lo-c)%8,ii)-count*ii
            if count<c:
                offsets+=window(w,c-count,-1,(lo-c+count)%8,ii)-(c-count)*ii
    offsets+=window(w,count,-1,lo%8,ii)-count*ii
    steps=c*groups*(groups+1)//2-(c-count)+c-1
    # One command per wave. The final outgoing phase precedes the first
    # new packet by a slot. Its last beat is included above in the DMA wait.
    clocks+=steps*ii+LAUNCH*groups*(groups+1)//2+offsets
    return dict(cycles=clocks,slots=steps,overhead=clocks-steps*ii,
                pairs=0,bytes=n*(2*Q+KV))
