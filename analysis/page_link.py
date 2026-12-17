"""Independent timing model for deterministic, shared page transfers.

The producer and consumer have one half-duplex link. Each eligible clock
advances the current transfer until its whole-cycle beat cost is paid.
If RTL withdraws ready for a bank conflict, partial transfer progress
pauses. No unused bandwidth accumulates. Design clocks may differ.
"""
import csv
from functools import lru_cache
from math import ceil
from pathlib import Path


FULL=1000/6
TABLE=Path(__file__).resolve().parents[1]/'results/stationary/page_link.csv'
NAMES=('expanded_cache','paged_wave','paged_overlap')


def costs(b_per_6ns,mhz):
    if b_per_6ns<=0 or mhz<=0:
        raise ValueError('Expected positive bandwidth and clock.')
    return tuple(max(1,ceil(n*mhz/FULL/b_per_6ns-1e-10)) for n in (16,8))


def expanded(pages,big,small):
    # Each complete row is available the clock after its final transfer.
    # A prime is required before a 115-cycle key step. Subsequent primes
    # run on the last cycle of the prior step when the input is ready.
    starts=[big-1]
    key_ready=[(j+1)*32*big for j in range(8)]
    q_ready=[key_ready[-1]+(pair+1)*64*small for pair in range(4)]
    cursor=0
    output=q_ready[-1]
    for page in range(pages):
        final=page==pages-1
        if final:
            output=max(output,key_ready[-1])
        write_after=max(key_ready[-1],q_ready[-1])
        for pair in range(4):
            for j in range(2*pair+2 if final else 8):
                cursor=max(cursor,q_ready[pair]+1,key_ready[j]+1)+115
                if pair==3 and not final:
                    start=max(cursor,write_after)
                    if not j:
                        starts.append(start+big-1)
                    key_ready[j]=write_after=start+32*big
            if final:
                output=max(cursor,output)+2*(small+32*big)
    return output,tuple(starts)


def serialized(pages,big,small):
    # Q0 starts after a 32-word fill. The six middle arrivals and Q7
    # follow on their own 32*small grid. All are in place by pair 1.
    end_q7=256*big+256*small
    extra=pages-1
    starts=[big-1]
    for page in range(extra):
        starts.append(end_q7+24*32+184+page*(256*big+31*32+184)+big-1)
    return end_q7+extra*(256*big+31*32+184)+12*32+64+184+8*(small+32*big),tuple(starts)


def overlap(pages,big,small):
    # Following each Q7 launch the old key pair becomes writable after
    # 184 clocks. A refill word for segment s must also avoid concurrent
    # K reads from launch ages 32s, 32s+4, ... 32s+28.
    t=slot=256*big+32*small
    q8=256*big+256*small
    grants=0
    starts=[big-1]
    available=[0]*4
    # A contiguous fill of 64 K/V words makes a pair eligible.
    filled=256
    launches=set()
    for page in range(pages):
        final=page==pages-1
        for pair in range(4):
            for pos in range(2*pair if final else 0,8):
                target=page*256+(pair+1)*64
                q_time=256*big+32*(pos+1)*small
                fired=False
                while not fired:
                    if t==slot:
                        slot+=32
                        if t>=q_time and filled>=target:
                            fired=True
                            launches.add(t)
                            last=t
                            if pos==7:
                                available[pair]=t+184
                                if final and pair==2:
                                    slot+=64
                    if (t>=q8 and filled<pages*256 and t>=available[filled//64%4]):
                        segment=filled//8%4
                        conflict=(t-slot)%4==0 and any(t-32*segment-x in launches for x in range(0,32,4))
                        if not conflict:
                            grants+=1
                            if grants==big:
                                if filled%256==0:
                                    starts.append(t)
                                grants=0
                                filled+=1
                    t+=1
    assert filled==pages*256 and len(starts)==pages
    return last+184+8*(small+32*big),tuple(starts)


@lru_cache(maxsize=256)
def schedule(design,pages,big,small):
    if design not in NAMES or pages<1 or pages>65535 or min(big,small)<1:
        raise ValueError('Unknown design, page count or service cost.')
    return {'expanded_cache':expanded,'paged_wave':serialized,
            'paged_overlap':overlap}[design](pages,big,small)


@lru_cache(maxsize=1024)
def _cache_step(big,small,state,final):
    # Times are relative to the first launch opportunity of this page.
    # -1 means ready in time to prime during the preceding clock.
    keys,queries=state
    nxt=[]
    cursor=0
    emit=write=max(keys[-1],queries[-1])
    for pair in range(4):
        for j in range(2*pair+2 if final else 8):
            cursor=max(cursor,queries[pair]+1,keys[j]+1)+115
            if pair==3 and not final:
                write=max(cursor,write)+32*big
                nxt.append(write)
        if final:
            emit=max(emit,cursor)+2*(small+32*big)
    if final:
        return emit,None
    return cursor,(tuple(max(-1,v-cursor) for v in nxt),(-1,)*4)


@lru_cache(maxsize=1024)
def _wave_step(big,small,state,final):
    # Canonicalize only the state capable of affecting subsequent clocks.
    # Earlier launches expire after 128 clocks. Release takes 184 clocks.
    slot,q8,filled,grants,release,live=state
    launch_set=set(live)
    available=list(release)
    t=0
    pair=pos=0
    while pair<4:
        if t==slot:
            slot+=32
            if t>=q8-(7-pos)*32*small and filled>=64*(pair+1):
                launch_set.add(t)
                if pos==7:
                    available[pair]=t+184
                    pair+=1
                    if final and pair==3:
                        slot+=64
                    pos=2*pair if final else 0
                else:
                    pos+=1
        if t>=q8 and filled<(256 if final else 512) and t>=available[filled//64%4]:
            age=32*(filled//8%4)
            if (t-slot)%4 or all(t-age-x not in launch_set for x in range(0,32,4)):
                grants+=1
                if grants==big:
                    filled+=1
                    grants=0
        t+=1
    if final:
        return t+183+8*(small+32*big),None
    assert filled>=256 and t>=q8
    return t,(slot-t,0,filled-256,grants,tuple(max(0,v-t) for v in available),
              tuple(sorted(v-t for v in launch_set if v>=t-127)))


@lru_cache(maxsize=64)
def _curve(design,big,small):
    # Visit each prefix once. Finalize it with a diagonal page without
    # altering the stored prefix, then continue with another dense page.
    if design=='expanded_cache':
        step=_cache_step
        start=0
        state=(tuple((j+1)*32*big for j in range(8)),
               tuple(256*big+(pair+1)*64*small for pair in range(4)))
    else:
        step=_wave_step
        start=256*big+32*small
        state=(0,224*small,256,0,(0,)*4,())
    totals=[]
    def value(n):
        nonlocal start,state
        while len(totals)<n:
            totals.append(start+step(big,small,state,True)[0])
            elapsed,state=step(big,small,state,False)
            start+=elapsed
        return totals[n-1]
    return value


def cycles(design,pages,b_per_6ns=16,mhz=FULL):
    """Elapsed tile clocks for eight queries and pages * 8 keys."""
    if design not in NAMES or pages<1 or pages>65535:
        raise ValueError('Unknown design or page count.')
    big,small=costs(b_per_6ns,mhz)
    if design=='paged_wave':
        return 256*big+256*small+(pages-1)*(256*big+31*32+184)+12*32+64+184+8*(small+32*big)
    return _curve(design,big,small)(pages)


def check(path=TABLE):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==15 and len({r['input_sha256'] for r in rows})==1
    assert {(r['design'],int(r['b_per_6ns'])) for r in rows}=={
        (d,b) for d in NAMES for b in (1,2,4,8,16)}
    outputs={}
    for r in rows:
        d,p,b=r['design'],int(r['pages']),int(r['b_per_6ns'])
        big,small=costs(b,FULL)
        assert (big,small)==(int(r['kv_word_cycles']),int(r['q_word_cycles']))
        got=schedule(d,p,big,small)
        ref=int(r['cycles']),tuple(map(int,r['kv_starts'].split()))
        assert got==ref,(d,p,b,got,ref)
        assert cycles(d,p,b)==ref[0]
        assert outputs.setdefault(d,r['output_sha256'])==r['output_sha256']
    assert outputs['paged_wave']==outputs['paged_overlap']
    for p in (1,2,3,4,8,16):
        assert cycles('expanded_cache',p)==2687+3680*(p-1)
        assert cycles('paged_wave',p)==1408+1432*(p-1)
        assert cycles('paged_overlap',p)==1408+1024*(p-1)
    for big in range(1,17):
        for p in (1,2,4,8,16):
            for d in NAMES:
                expected=schedule(d,p,big,(big+1)//2)[0]
                assert cycles(d,p,16/big)==expected,(d,p,big,expected,cycles(d,p,16/big))
    print('PASS',len(rows),'RTL timings and first accepted beat per page, 240 service and prefix checks')


if __name__=='__main__':
    check()
