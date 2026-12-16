"""Cold causal prefill, fixed clustered KV queues versus two prefix sources.

All clocks are projected. The near-term models of DMA overlap and selector
area are exposed separately. Each design keeps one hardware configuration
across all requests. Run with assertions enabled.
"""
from functools import lru_cache

from cluster_dual import run_dual
from gap_wave import (ROOT, CAP, H, II, D, LOCAL, SRAM, ROW, Q, KV, LAUNCH,
                      CarryDram, read, write, starts, direct, cold, window)
from real_trace import histogram

OUT = ROOT/'results/cluster'
CTRL = CAP//100
TAGS = ('code','conv','pooled')
SIZES = (2,4,8)
MUX = 1862  # 0.001 um^2 per MUX2_X1, Nangate45 typical


@lru_cache(None)
def costs(w):
    src = ROOT/'results'
    per_head = next(float(r['area_um2']) for r in read(src/'asic/unit/area.csv')
                    if int(r['width'])==w)
    kv = float(read(src/f'linked/kv{w}_estimate.csv')[0]['area_um2'])
    path = 'overlay.csv' if w==4 else 'overlay8.csv'
    overlay = {r['case']:float(r['overlay_um2']) for r in read(src/'asic'/path)
               if int(r['heads'])==H and int(r['lanes'])==w}
    delta = (overlay['ram']-overlay['broadcast'])/3
    return H*round(1000*per_head), 4*round(1000*kv), round(1000*delta)


@lru_cache(None)
def queues(c,k):
    # Physical source serves column 0. Columns 1..K-1 need K-1 local banks.
    return tuple((max(1,j),min(j+k,c)-max(1,j)) for j in range(0,c,k))


def area(w,c,k,control=CTRL):
    pe,src,relay = costs(w)
    if k:
        selectors = sum(d*(d-1) for _,d in queues(c,k))*32*w*MUX
        return control+src+c*(pe+relay)+selectors
    return control+src+c*pe


def fit(w,k,control=CTRL):
    pe,src,_ = costs(w)
    c = (CAP-control-src)//pe
    while area(w,c,k,control)>CAP:
        c -= 1
    assert area(w,c,k,control)<=CAP<area(w,c+1,k,control)
    return c


def pair_counts(n,c,k,parity=True):
    """One logical transfer equals one complete 512-byte K+V token."""
    groups = starts(n,c)
    start = len(groups)%2
    prefix = groups[0][1] if start else 0
    wave = reads = writes = stage = 0
    layout = queues(c,k)
    s = sum(j for j,_ in layout)
    for t in range(start,len(groups),2):
        a,b = groups[t]
        _,h = groups[t+1]
        prefix += b
        wave += h
        stage += h if parity and a%2==0 else 0
        reads += (c-1)*h-c*(c-1)//2
        writes += len(layout)*h-s
    assert prefix+wave == sum(b for _,b in groups)
    return dict(blocks=len(groups),prefix=prefix,wave=wave,
                pair_source=prefix+wave,queue_reads=reads,queue_writes=writes,
                stage_rw=stage,relay_writes=reads,raw_chain_writes=reads+(c-1)*(len(groups)//2),
                pair_local_reads=reads+stage,
                pair_local_writes=writes+stage)


def overlap(n,w,c,staged):
    """Expose only the DMA cycles that extend beyond the surrounding work.

    A paired rolling diagonal starts after a+1 slots. Its last output may
    continue until the next staged Q window or the final reverse drain.
    The old fixed cost of each staggered prefetch lead is left intact.
    """
    groups = starts(n,c)
    hidden = 0
    ii = II[w]
    for i,(a,b) in enumerate(groups):
        if i and (len(groups)-i)%2:
            continue
        reverse = (len(groups)-i)%2==0
        size = b-a
        lead = 8
        if i+1<len(groups):
            addr = (b+c-size if reverse else b)%8
            count = min(4,size)
            first = size-count if reverse else 0
            lead = CarryDram(512,row_bytes=ROW).reserve(8,(addr+first)*Q,count*Q,False)
        hidden += min(lead,(a+1)*ii)
        if reverse:
            duration = window(w,size,addr,a%8,ii,reverse_q=True)
            trailing = duration-lead-size*ii
            # Whole rows loaded and extracted in their own slots. Only
            # DMA return/tail latency may extend past the last such slot.
            spare = a+c+1
            if i+2<len(groups) and staged:
                spare -= c
            assert trailing>=0 and spare>=1
            hidden += min(trailing,spare*ii)
    return hidden


def pair_time(n,w,c,prefetch=True):
    p = direct(w,n,c,True,prefetch)
    hide = overlap(n,w,c,p['staged'])
    clocks = p['cycles']-hide
    init = cold(n)
    launch = ((n+c-1)//c)*(LAUNCH+D//w)
    io = clocks-init-launch-p['slots']*II[w]
    assert io>=0
    return dict(paired=clocks,padded_pair=p['cycles'],pair_hidden=hide,
                pair_slots=p['slots'],pairs=p['pairs'],staged=p['staged'],
                cold=init,pair_launch=launch,pair_io=io)


@lru_cache(None)
def dual_rows(w,c,tight=True):
    return [run_dual(r['tokens'],w,c,tight) for r in inputs()]


@lru_cache(None)
def inputs():
    rows = histogram()
    for r in rows:
        r['pooled'] = r['code']+r['conv']
    assert len(rows)==4119 and [sum(r[t] for r in rows) for t in TAGS]==[8819,19366,28185]
    return rows


@lru_cache(None)
def pair_rows(w,c):
    return [pair_time(r['tokens'],w,c) for r in inputs()]


def geometry(w,k):
    c,b = fit(w,k),fit(w,0)
    return dict(lanes=w,k=k,columns=c,dual_columns=b,dual0=b-b//2,dual1=b//2)


def lengths(w,k):
    geo = geometry(w,k)
    c,b = geo['columns'],geo['dual_columns']
    assert 2*(D//w)<=II[w] and D//w+Q//LOCAL<=II[w]
    for r,p,d,old,padded in zip(inputs(),pair_rows(w,c),dual_rows(w,b),
                                 dual_rows(w,b-b%2,False),dual_rows(w,b,False)):
        n = r['tokens']
        counts = pair_counts(n,c,k)
        useful = n*(n+1)//2
        free = n*KV+int(bool(p['staged']))*c*Q
        assert free<=SRAM
        common = n*KV
        pair_scratch = common+counts['pair_source']*KV+2*p['staged']*c*Q
        dual_scratch = common+d['dual_source']*KV
        dram = n*(KV+2*Q)
        for elapsed, traffic in [(p['paired'],pair_scratch),(d['dual'],dual_scratch)]:
            assert traffic<=LOCAL*elapsed and dram<=512*elapsed
        extra = d['dual']-p['paired']
        yield dict(**geo,**r,**p,**d,**counts,dram_bytes=dram,
                   active_column_keys=useful,active_head_keys=useful*H,
                   pe_word_reads=96*useful*H,pe_word_writes=(64*useful+32*n)*H,
                   pair_spare_column_keys=c*p['pair_slots']-useful,
                   dual_spare_column_keys=(b-b//2)*d['dual_busy0']+(b//2)*d['dual_busy1']-useful,
                   pair_scratch_bytes=pair_scratch,dual_scratch_bytes=dual_scratch,
                   pair_peak_scratch=free,dual_peak_scratch=common,
                   pair_token_reads=counts['pair_source']+counts['pair_local_reads'],
                   pair_token_writes=n+counts['pair_local_writes'],
                   dual_token_reads=d['dual_source'],dual_token_writes=n,
                   pair_kv_rd64=64*(counts['pair_source']+counts['pair_local_reads']),
                   pair_kv_wr64=64*(n+counts['pair_local_writes']),
                   dual_kv_rd64=64*d['dual_source'],dual_kv_wr64=64*n,
                   padded_dual=padded['dual'],equal_padded_dual=old['dual'],
                   spare_cycles=extra,power_headroom_pct=100*extra/p['paired'],
                   break_even_ns=5*d['dual']/p['paired'])


def summarize(rows,t):
    first = rows[0]
    w,k,c,b = [first[f] for f in ('lanes','k','columns','dual_columns')]
    n = sum(r[t] for r in rows)
    def total(col):
        return sum(r[t]*r[col] for r in rows)
    pair,dual = total('paired'),total('dual')
    slack = dual-pair
    pe,src,relay = costs(w)
    overhead = area(w,c,k)-CTRL-src-c*(pe+relay)
    ratio = dict(trace=t,requests=n,**geometry(w,k),pe_um2=pe/H/1000,relay_um2=relay/1000,
                 selector_um2=overhead/1000,area_mm2=area(w,c,k)/1e9,
                 dual_area_mm2=area(w,b,0)/1e9,pair_free_um2_col=(CAP-area(w,c,k))/1000/c,
                 dual_free_um2_col=(CAP-area(w,b,0))/1000/b,
                 group_banks=c-1,stage_banks=1,clusters=len(queues(c,k)),
                 pair_ms=5e-6*pair/n,dual_ms=5e-6*dual/n,
                 saved_pct=100*slack/dual,power_headroom_pct=100*slack/pair,
                 break_even_ns=5*dual/pair,spare_cycles_per_slot=slack/total('pair_slots'),
                 spare_cycles_per_block=slack/total('blocks'),
                 wins=sum(r[t] for r in rows if r['paired']<r['dual']),
                 ties=sum(r[t] for r in rows if r['paired']==r['dual']),
                 fewer_local_writes_pct=100*(1-total('pair_local_writes')/total('pair_local_reads')),
                 max_live_bytes=max(r['pair_peak_scratch'] for r in rows if r[t]))
    for field in ('padded_pair','padded_dual','equal_padded_dual','dual_floor'):
        ratio[field+'_ms'] = 5e-6*total(field)/n
    for field in list(first)[list(first).index('paired'):]:
        if field not in ('break_even_ns','power_headroom_pct','pair_peak_scratch','dual_peak_scratch'):
            ratio['sum_'+field] = total(field)
    ratio['sum_tokens'] = total('tokens')
    return ratio


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    all_rows,results = [],[]
    for w in II:
        for k in SIZES:
            rows = list(lengths(w,k))
            all_rows.extend(rows)
            group = [summarize(rows,t) for t in TAGS]
            results.extend(group)
            print(w,k,[(v['columns'],round(v['pair_ms'],6),round(v['dual_ms'],6),
                        round(v['power_headroom_pct'],4)) for v in group],flush=True)
    write(OUT/'trace_lengths.csv',all_rows)
    write(OUT/'trace_summary.csv',results)


if __name__=='__main__':
    main()
