"""Check timed batches and compute descriptive paired bootstrap intervals."""
import csv
import json

from benchmark_activations import OUT, PROMPTS, np, save


def read(stem):
    with (OUT/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))


def main():
    rng=np.random.default_rng(218079)
    n=json.loads((OUT/'host.json').read_text())['repeat']
    raw=read('cpu_runs')
    medians={(r['label'],int(r['tokens']),r['method']):float(r['median_ms']) for r in read('cpu')}
    rows=[]
    for label in PROMPTS:
        for size in (128,512,1024,2048):
            times={}
            for m in ('kv_pass','q_tiled','dense'):
                samples=[r for r in raw if (r['label'],int(r['tokens']),r['method'])==(label,size,m)]
                assert [int(r['iteration']) for r in samples]==list(range(n))
                x=np.array([float(r['ms']) for r in samples])
                assert np.all(x>0) and np.median(x)==medians[label,size,m]
                times[m]=x
            sample=rng.integers(n,size=(10000,n))
            for m in ('dense','q_tiled'):
                a,b=times[m],times['kv_pass']
                dist=np.median(a[sample],axis=1)/np.median(b[sample],axis=1)
                low,high=np.quantile(dist,[.025,.975])
                rows.append(dict(label=label,tokens=size,baseline=m,repeats=n,
                                 ratio=np.median(a)/np.median(b),resample_lo=low,resample_hi=high,
                                 kv_faster_runs=np.sum(b<a)))
    save('paired',rows)


if __name__=='__main__':
    main()
