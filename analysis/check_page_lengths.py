"""Audit paged command recurrence and replay every recorded Azure prompt length."""
import argparse
from collections import Counter,defaultdict
import csv
from functools import lru_cache

from stripe_trace import OUT,read,requests

NAMES=('paged_wave','paged_overlap','expanded_cache')
# Cycles exclude the command handshake, like the RTL ledger.
BASE=(1408,1408,2687)
STEP=(1432,1024,3680)


@lru_cache(maxsize=None)
def wave_schedule(pages,overlap):
    """Build all 40 single-port bank calendars independently of the RTL.

    A write labels the physical word with its page and logical operand.
    Reads must see that exact label. A tagged U write represents both
    successive key updates in the pair, including an identity when masked.
    """
    ops=defaultdict(dict)
    def use(t,bank,row,write,label):
        assert 0<=bank<40 and 0<=row<32
        assert bank not in ops[t],(t,bank,label,ops[t].get(bank))
        ops[t][bank]=(row,write,label)
    def state(t,q,w,write,tag):
        for half in (0,1):
            use(t,24+4*(q//2)+2*(w%2)+half,16*(q%2)+w//2,write,(tag,q,w,half))
    for q in range(8):
        for w in range(32):
            use(256+32*q+w,16+q,w,True,(q,w))
    slot=288
    last={}
    release={}
    target={}
    for p in range(pages):
        for pair in range(4):
            tag=4*p+pair
            for q in range(2*pair if p==pages-1 else 0,8):
                # Space launches 32 clocks and do not read the same Q
                # twice until the preceding 128-element stream has ended.
                issue=max(slot,last.get(q,0)+128)
                last[q]=issue
                target.setdefault(tag,issue)
                for w in range(32):
                    use(issue+4*w,16+q,w,False,(q,w))
                    for c in (0,1):
                        k=2*pair+c
                        use(issue+4*w,2*(w//8)+c,8*pair+w%8,False,(p,k,w))
                        if p<pages-1 or k<=q:
                            use(issue+145+3*c+w,8+k,w,False,(p,k,w))
                    if tag:
                        state(issue+145+w,q,w,False,tag-1)
                    state(issue+152+w,q,w,True,tag)
                slot=issue+32
                if q==7:
                    release[tag]=issue+184
        if not overlap:
            slot=release[4*p+3]+256
    starts=[]
    margin=[]
    t=0
    for p in range(pages):
        for pair in range(4):
            tag=4*p+pair
            if p:
                t=max(t,release[tag-4] if overlap else release[4*p-1])
            for k in (2*pair,2*pair+1):
                for w in range(32):
                    bank=2*(w//8)+k%2
                    while bank in ops[t]:
                        assert overlap
                        t+=1
                    if k==w==0:
                        starts.append(t)
                    use(t,bank,8*pair+w%8,True,(p,k,w))
                    use(t,8+k,w,True,(p,k,w))
                    t+=1
            if p:
                margin.append(target[tag]-t)
                assert margin[-1]>=0
    end=release[4*pages-1]
    for q in range(8):
        for w in range(32):
            state(end+33*q+w,q,w,False,4*(pages-1)+q//2)
    words={}
    writes=reads=0
    for t in sorted(ops):
        for bank,(row,write,label) in ops[t].items():
            if write:
                writes+=1
                words[bank,row]=label
            else:
                reads+=1
                assert words[bank,row]==label,(t,bank,row,label)
    return end+264,starts,reads,writes,min(margin,default=None)


@lru_cache(maxsize=None)
def cached_schedule(pages):
    # Two Q rows must arrive before the one-clock prime. Every 115
    # clocks release one key on the final pair. Check each refill ends
    # before its next prime and each output pair clears before reuse.
    t=256+64+1
    emitted=0
    release={}
    target={}
    for p in range(pages):
        for pair in range(4):
            assert t>=(256+64*(pair+1))
            for key in range(2*pair+2 if p==pages-1 else 8):
                target.setdefault((p,key),t-1)
                t+=115
                if pair==3:
                    release[p,key]=t
            if p==pages-1:
                assert emitted<=t
                emitted=t+66
    starts=[0]
    t=512
    for p in range(1,pages):
        for key in range(8):
            t=max(t,release[p-1,key])
            if key==0:
                starts.append(t)
            t+=32
            if (p,key) in target:
                assert t<=target[p,key]
    return emitted,starts


def check():
    ledger={}
    for d,name in enumerate(NAMES):
        by_job={}
        for r in read(OUT/(name+'.csv')):
            p,stall=int(r['pages']),int(r['stalls'])
            job=r['source'],p,stall
            assert job not in by_job
            by_job[job]=r
            assert int(r['kv_tokens'])==8*p and int(r['tokens'])==8 and int(r['heads'])==1
            assert [int(r[x]) for x in ('kv_cycles','q_cycles','output_cycles')]==[256*p,256,264]
            assert int(r['cycles'])==int(r[name+'_cycles'])==int(r['last_output'])+1
            assert int(r['visits'])==20+32*(p-1) and int(r['valid_updates'])==36+64*(p-1)
            assert float(r['max_abs_error'])<5e-6
            if stall:
                assert all(int(r[x])>0 for x in ('kv_wait','q_wait','out_wait'))
                continue
            if name=='expanded_cache':
                cycles,starts=cached_schedule(p)
                reads=64*int(r['visits'])+96*int(r['valid_updates'])
                writes=512*p+256+64*int(r['valid_updates'])
            else:
                cycles,starts,reads,writes,margin=wave_schedule(p,d==1)
            assert int(r['cycles'])==cycles==BASE[d]+STEP[d]*(p-1)
            assert list(map(int,r['kv_starts'].split()))==starts
            assert [int(r['ram_reads']),int(r['ram_writes'])]==[reads,writes]
        for (src,p,stall),r in by_job.items():
            ref=by_job[src,p,0]
            for key in ('input_sha256','output_sha256'):
                assert r[key]==ref[key] and len(r[key])==64
        for r in read(OUT.parent/'asic'/(name+'_reference.csv')):
            assert r==by_job[r['source'],int(r['pages']),0]
        ledger[name]=by_job
    wave,over,cache=(ledger[n] for n in NAMES)
    assert len(wave)==21 and wave.keys()==over.keys()==cache.keys()
    for job,w in wave.items():
        assert w['input_sha256']==over[job]['input_sha256']==cache[job]['input_sha256']
        assert w['output_sha256']==over[job]['output_sha256']
    print('PASS',len(wave),'shared commands per design. Minimum steady refill slack',
          wave_schedule(16,True)[-1],'clocks.')
    sequence={}
    common_inputs={}
    for row in read(OUT/'page_sequence.csv'):
        name=row['design']
        d=NAMES.index(name)
        src=row['source']
        stress=int(row['abort_and_stall'])
        assert (name,src,stress) not in sequence
        sequence[name,src,stress]=row
        assert int(row['pad'])+int(row['tokens'])==24 and int(row['commands'])==3
        assert [int(row[k]) for k in ('kv_beats','q_beats','out_beats')]==[1536,768,792]
        assert int(row['checked_fp32_words'])==3120 and float(row['max_abs_error'])<5e-6
        finish=list(map(int,row['command_finishes'].split()))
        expected=[p*(BASE[d]+1)+STEP[d]*p*(p-1)//2 for p in (1,2,3)]
        assert finish[-1]==int(row['cycles']) and len(finish)==3
        if stress:
            assert int(row['paused_link_cycles'])>0 and all(x>y for x,y in zip(finish,expected))
        else:
            assert finish==expected and not int(row['paused_link_cycles'])
        if src=='reuse':
            ref,=read(OUT.parent/'asic'/(name+'_prefill_reference.csv'))
            assert ref['output_sha256']==row['output_sha256'] and ref['cycles']==row['cycles']
            assert list(map(int,ref['command_starts'].split()))==[0,*finish[:-1]]
            for key in ('input_sha256','command1_input_sha256','command2_input_sha256','command3_input_sha256'):
                assert ref[key]==common_inputs.setdefault(key,ref[key])
            for suffix in ('input_sha256','output_sha256'):
                assert ref['command3_'+suffix]==ledger[name][src,3,0][suffix]
    for name in NAMES:
        for src,stress in (('baseline',0),('reuse',0),('random',0),('random',1)):
            digest=sequence[name,src,stress]['output_sha256']
            assert digest==sequence[name,src,0]['output_sha256']
            if name!='expanded_cache':
                assert digest==sequence['paged_wave',src,0]['output_sha256']
    assert len(sequence)==12
    print('PASS',len(sequence),'complete prefill sequences')


def summarize(tag,lo,hi,counts):
    groups=Counter()
    for (s,n),count in counts.items():
        if (tag=='pooled' or s==tag) and lo<=n<=hi:
            groups[n]+=count
    q=sum(g*((n+7)//8) for n,g in groups.items())
    earlier=sum(g*((n+7)//8)*((n+7)//8-1)//2 for n,g in groups.items())
    raw=sum(n*g for n,g in groups.items())
    useful=sum(n*(n+1)//2*g for n,g in groups.items())
    work=36*q+64*earlier
    assert work==sum(8*((n+7)//8)*(8*((n+7)//8)+1)//2*g for n,g in groups.items())
    cycles=[(b+1)*q+s*earlier for b,s in zip(BASE,STEP)]
    return dict(trace=tag,min_length=lo,max_length=hi,requests=sum(groups.values()),
                tokens=raw,pad_tokens=8*q-raw,commands=q,earlier_pages=earlier,
                useful_updates=useful,executed_updates=work,
                payload_bytes=8*(512*(q+earlier)+776*q),
                **{name+'_cycles':t for name,t in zip(NAMES,cycles)},
                wave_rate=cycles[2]/cycles[0],overlap_rate=cycles[2]/cycles[1],
                tie_clock_fraction=cycles[1]/cycles[2])


def results():
    data=requests()
    counts=Counter((tag,n) for tag,i,n in data)
    assert len(data)==28185 and len({n for tag,n in counts})==4119
    rows=[summarize(tag,1,14050,counts) for tag in ('pooled','code','conv')]
    lo=1
    for hi in (8,16,24,32,64,128,256,512,1024,2048,4096,8192,14050):
        rows.append(summarize('pooled',lo,hi,counts))
        lo=hi+1
    for key in list(rows[0])[3:-3]:
        assert sum(r[key] for r in rows[3:])==rows[0][key]==rows[1][key]+rows[2][key]
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    check()
    path=OUT/'page_lengths.csv'
    rows=results()
    if args.write:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    print('PASS',rows[0])
