"""Project the measured no-overlap KV64 controller. Preserve the paper model."""
import csv
from math import ceil
from pathlib import Path

from kv_reuse_model import kv_stationary_metrics

OUT = Path(__file__).resolve().parents[1]/'results'/'kv_stationary'
D, L, U, IO, ACC = 128, 4, 7, 2, 4
MODES = ('decode','causal','dense')


def score_slots(c, q):
    """At column j the lower wave leads the upper by (U-1)*j clocks.
    Credit simultaneous pops. Store only FP32 scores, with no tag charge.
    """
    gap = ceil(D/L)
    return sum(min(q,ceil(j*(U-1)/gap)) for j in range(1,c))


def project(h,t,p,mode,bw=512,capacity=None):
    """External bytes use FP16 Q/K/V/Y and FP32 (m,l,O) on spill.
    The original model uses 2-byte values for both. Its carry never spills.
    """
    assert t%p==0 and mode in MODES
    c = t//p
    original = kv_stationary_metrics(h,t,D,h,c,IO,bw,4,D,L,
                                    query_tokens=1 if mode=='decode' else t,
                                    num_passes=p,causal=mode=='causal')
    assert original['reinject_cycles']==14
    pair = 2*D*IO
    word = h*D*IO
    carry = h*(D+2)*ACC
    fit = t if capacity is None else capacity//carry
    core = peak = external = moved = spill = prev = bounded = 0
    for b in range(0,t,c):
        q = dict(decode=1,causal=t-b,dense=t)[mode]
        retire = c if mode=='causal' else (q if b+c==t else 0)
        live = q-retire
        peak = max(peak,live*carry)
        # Keep a suffix in local memory across boundaries. As queries finish,
        # the size of the spilled prefix shrinks. Charge both directions.
        outgoing = max(0,live-fit)*carry
        spill += prev+outgoing
        stream = (q+retire)*word
        external += stream+c*pair
        moved += live*carry*2
        execution = (q-1)*ceil(D/L)+D+h+c*U
        core += D+execution
        # The controller serializes installation. Allow perfect overlap of
        # Q, return and spill service within execution. Optimistic envelope.
        bounded += max(D,ceil(c*pair/bw))+max(execution,ceil((stream+prev+outgoing)/bw))
        prev = outgoing
    assert prev==0 and spill<=moved
    assert original['total_dram_bytes']==external
    assert original['peak_carry_bytes']*ACC==peak*IO
    assert original['spill_read_write_bytes']*ACC==moved*IO
    qmax = 1 if mode=='decode' else t
    score_payload = h*ACC*score_slots(c,qmax)
    return dict(mode=mode,heads=h,tokens=t,passes=p,cols=c,bw=bw,
                carry_capacity='unlimited' if capacity is None else capacity,
                paper_cycles=original['total_cycles'],paper_boundary=(p-1)*14,
                ideal_cycles=core,bandwidth_floor_cycles=bounded,
                shared_kv_bytes=c*pair,replicated_kv_bytes=c*pair*h,
                min_score_payload_bytes=score_payload,
                local_payload_bytes=c*pair*h+peak+score_payload,
                peak_carry_bytes=peak,carry_read_write_bytes=moved,spill_bytes=spill,
                dram_bytes=external+spill)


def main():
    rows = []
    for h in (4,64):
        for t in (32,512,2048,8192,32768):
            for bw in (16,64,512):
                for cap in (None,2**20,0):
                    for mode in MODES:
                        base = project(h,t,1,mode,bw,cap)
                        for p in (1,2,4,8,16):
                            row = project(h,t,p,mode,bw,cap)
                            for key in ('paper_cycles','ideal_cycles','bandwidth_floor_cycles','dram_bytes'):
                                row[key+'_over_p1'] = row[key]/base[key]
                            rows.append(row)
                            if h==64 and t==8192 and bw==512 and cap!=0 and p in (1,2,4,8,16):
                                print(mode,p,cap,*(round(row[k+'_over_p1'],4) for k in
                                      ('paper_cycles','ideal_cycles','bandwidth_floor_cycles')),
                                      row['peak_carry_bytes'],row['spill_bytes'])
    with (OUT/'verification.csv').open() as f:
        samples=list(csv.DictReader(f))
    for run in samples:
        mode = 'decode' if int(run['decode']) else 'causal' if int(run['causal']) else 'dense'
        estimate=project(int(run['heads']),32,int(run['passes']),mode)
        assert estimate['ideal_cycles']==int(run['cycles'])
    assert len(samples)==9
    if (OUT/'timing.csv').is_file():
        with (OUT/'timing.csv').open() as f:
            samples = list(csv.DictReader(f))
        assert len(samples)==9
        for run in samples:
            estimate=project(int(run['heads']),32,int(run['passes']),run['mode'])
            assert estimate['ideal_cycles']==int(run['cycles'])
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'projection.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
