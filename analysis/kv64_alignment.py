"""Count live score slots exactly, and charge Q pipeline registers in both paths."""
import csv
from math import ceil
from kv64_projection import OUT, D, L, U, IO, ACC, score_slots


def count(h,c,t,q):
    # At column j the delay between a completed dot and the incoming
    # state is j*(U-1). A full ring with a simultaneous pop can accept a push.
    links = h*(c-1)
    occupied = h*score_slots(c,q)
    gap = ceil(D/L)
    declared = links*(2+((c-1)*(U-1))//gap)
    payload = L*IO*8
    control = L*(1+16+16)
    raw = occupied*ACC*8+links*payload
    aligned = U*links*payload
    # Pessimistic check. Even charging the explicit Q metadata while
    # making score metadata FREE, does aligning still save storage?
    loose = links*(payload+control)+occupied*ACC*8
    strict = U*links*(payload+control)
    return dict(heads=h,tokens=t,cols=c,queries=q,passes=t//c,
                min_score_slots=occupied,
                uniform_ring_capacity=declared,
                original_payload_bytes=raw//8,aligned_payload_bytes=aligned//8,
                extra_Q_control_bits=(U-1)*links*control,
                original_bits_with_q_metadata=loose,
                aligned_bits_with_q_metadata=strict,
                payload_ratio=raw/aligned,ratio_with_q_metadata=loose/strict,
                rtl_fp64_link_plus_queue_bits=links*L*(64+33)+declared*(64+17),
                rtl_fp64_aligned_link_bits=U*links*L*(64+33))


def verify():
    # Simulate the occupancy independently. Verify the phase of every
    # delayed score for each geometry. Same-edge pops precede pushes.
    gap=ceil(D/L)
    for c in (2,8,16,32,64,256):
        for q in (1,7,32,129):
            observed=0
            for j in range(1,c):
                events=[]
                for i in range(q):
                    begin=i*gap+D
                    events.extend([(begin+j,1),(begin+U*j,-1)])
                peak=live=0
                for _,change in sorted(events):
                    live+=change
                    peak=max(peak,live)
                assert live==0
                observed+=peak
            assert observed==score_slots(c,q)
    with (OUT/'verification.csv').open() as f, (OUT/'aligned.csv').open() as g:
        original,aligned = list(csv.DictReader(f)),list(csv.DictReader(g))
        assert original==aligned and len(original)==9
        print('Matched',len(original),'traces,',sum(int(r['output_words']) for r in aligned),
              'outputs,',sum(int(r['states']) for r in aligned),'state updates per schedule')


if __name__=='__main__':
    verify()
    rows=[count(h,t//p,t,q) for h,t in ((4,32),(4,8192),(64,8192))
          for p in (1,2,4,8,16,32,64,128,256,512) if t//p>=2 for q in (t,1)]
    with (OUT/'alignment.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r['heads']==64 and r['queries']>1:
            print(r['cols'],round(r['payload_ratio'],3),round(r['ratio_with_q_metadata'],3))
