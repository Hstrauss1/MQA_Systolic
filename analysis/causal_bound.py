"""Independent arithmetic occupancy and perfect-scheduler bound, no DMA model."""
from pathlib import Path
import csv

OUT=Path(__file__).resolve().parents[1]/'results/cluster'


def triangle(n):
    return n*(n+1)//2


def idle(n,c):
    """Unused query-key positions. Each extra 2c rows adds zero idle slots."""
    r=n%(2*c)
    if r<=c:
        return c*r-triangle(r)
    return c*(r+1)-triangle(r)


def slots(n,c):
    assert n>0 and c>0
    count,mod=divmod(triangle(n)+idle(n,c),c)
    assert mod==0
    return count


def floor(n,c):
    """A query chain cannot be split and each physical column handles one pair."""
    return max(n,(triangle(n)+c-1)//c)


def main():
    with (OUT/'pipeline_lengths.csv').open() as f:
        data=[{k:int(v) for k,v in r.items() if k!='power_headroom_pct'} for r in csv.DictReader(f)]
    rows=[]
    for width,ii in [(4,115),(8,71)]:
        group=[r for r in data if r['lanes']==width]
        assert len(group)==len(set(r['tokens'] for r in group))==4119
        c,={r['columns'] for r in group}
        for r in group:
            n=r['tokens']
            assert r['slots']==slots(n,c)>=floor(n,c)
            assert r['active_head_keys']==triangle(n)*32
            assert r['unused_column_keys']==idle(n,c)
            assert min(slots(n,d) for d in range(1,c+1))==r['slots']
        for name in ('code','conv','pooled'):
            def total(fn):
                return sum(fn(r)*r[name] for r in group)
            active=total(lambda r:triangle(r['tokens']))
            actual=total(lambda r:r['slots'])
            lb=total(lambda r:floor(r['tokens'],c))
            cycles=total(lambda r:r['cycles'])
            rows.append(dict(trace=name,lanes=width,columns=c,jobs=total(lambda r:1),
                useful_keys=active,idle_keys=c*actual-active,slots=actual,
                minimum_slots=lb,at_floor=total(lambda r:int(r['slots']==floor(r['tokens'],c))),
                occupancy_pct=100*active/(c*actual),max_slot_saving_pct=100*(actual-lb)/actual,
                max_total_saving_fixed_io_pct=100*ii*(actual-lb)/cycles,
                non_kernel_pct=100*(cycles-ii*actual)/cycles))
            print(name, width, 'utilization %.5f%%, removable slot time <= %.5f%%' %
                  (rows[-1]['occupancy_pct'],rows[-1]['max_slot_saving_pct']))
    with (OUT/'causal_bound.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
