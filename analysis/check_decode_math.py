"""Check scaled MQA values independently of the cycle estimates.

One FP32 maximum recurrence feeds a queue of rescaling coefficients in
the overlap case. Numerator and denominator updates stay in token order
within each stripe. Each head has a separate query and shares the KV data.
"""
from collections import deque
import csv
import numpy as np

from decode_events import simulate_decode
from experiment_decode import OUT


def attention(scores, values, segments, overlap):
    heads, tokens = scores.shape
    dim = values.shape[1]
    maximum = np.full((segments, heads, 1), -np.inf, np.float32)
    denom = np.zeros_like(maximum)
    numer = np.zeros((segments, heads, dim), np.float32)
    fifo = deque()

    def consume():
        i, j, a, b = fifo.popleft()
        numer[i] = a*numer[i] + b*values[j]
        denom[i] = a*denom[i] + b

    for j in range(tokens):
        i = j % segments
        score = scores[:, j:j+1]
        new = np.maximum(maximum[i], score)
        fifo.append((i, j, np.exp(maximum[i]-new), np.exp(score-new)))
        maximum[i] = new
        # A scheduling perturbation only, not a FIFO sizing calculation.
        if not overlap or len(fifo) > 4:
            consume()
    while fifo:
        consume()
    for i in range(1, segments):
        new = np.maximum(maximum[0], maximum[i])
        a, b = np.exp(maximum[0]-new), np.exp(maximum[i]-new)
        numer[0] = a*numer[0] + b*numer[i]
        denom[0] = a*denom[0] + b*denom[i]
        maximum[0] = new
    return numer[0] / denom[0]


def check_slots(tokens, columns, mode):
    # Replay physical placement and access. A reversed short tile must
    # start at the far end and never read an old slot.
    trace = simulate_decode(tokens, columns, mode, trace=True)['trace']
    kv = [None]*columns
    order = []
    for e in trace:
        if e['event']=='kv_ready':
            kv[e['slot']] = e['token']
        if e['event']=='state_ready':
            order.append(kv[e['slot']])
    assert order == list(range(tokens))


def run():
    rng = np.random.default_rng(20261215)
    rows = []
    for t,c,case in [(1,16,'singleton'), (65,16,'odd'), (79,16,'reverse-tail'),
                     (257,64,'late-max'), (8192,2048,'ties'), (8192,2048,'random')]:
        for mode in ('feedback','alternating'):
            check_slots(t,c,mode)
        h, d = 64, 128
        q,k,v = [rng.normal(size=(n,d)).astype(np.float16).astype(np.float32)
                 for n in (h,t,t)]
        if case=='ties':
            k.fill(0)
        if case=='late-max':
            q.fill(1)
            k[-1].fill(2)
        logits = (q.astype(np.float64) @ k.astype(np.float64).T)/np.sqrt(d)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        reference = (weights @ v.astype(np.float64))/weights.sum(axis=1,keepdims=True)
        scores = (q @ k.T)/np.float32(np.sqrt(d))
        for groups in (1,2,4,8,16,32):
            if groups>t:
                continue
            a = attention(scores,v,groups,False)
            b = attention(scores,v,groups,True)
            np.testing.assert_array_equal(a,b)
            np.testing.assert_allclose(a,reference,rtol=1e-4,atol=1e-4)
            rows.append((case,t,c,groups,float(np.max(np.abs(a-reference)))))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'numeric.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['case','T','columns','stripes','max_abs_error'])
        out.writerows(rows)
    print(len(rows), 'FP32 comparisons passed. Worst error:',max(r[-1] for r in rows))


if __name__=='__main__':
    run()
