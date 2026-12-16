"""Cross-check the idealized schedule with explicit events and the 2-column RTL."""
import csv
import unittest

from stationary_overlap import check_schedule, count, OUT


class Schedule(unittest.TestCase):
    def test_tails_and_reuse(self):
        for c in range(1,12):
            for n in range(1,75):
                check_schedule(n,c)

    def test_rtl(self):
        seen=set()
        with (OUT/'refill.csv').open() as f:
            for row in csv.DictReader(f):
                n=int(row['n'])
                visits,serial,stagger=count(n,2)
                mode=row['mode']
                slots=stagger if mode=='stagger' else serial
                load=32*n if mode=='serial' else 32*min(n,2)+(n-1)//2
                self.assertEqual((visits,slots,115*slots+load),
                                 tuple(int(row[k]) for k in ('visits','slots','ideal')))
                if row['stall']=='0' and row['kv_gap']=='1':
                    self.assertEqual(row['clocks'],row['ideal'])
                    seen.add((n,mode))
        self.assertEqual(seen,{(n,m) for n in range(1,9) for m in ['serial','overwrite','stagger']})

    def test_traces(self):
        with (OUT/'overlap.csv').open() as f:
            rows=list(csv.DictReader(f))
        for c in (196,329):
            group={r['trace']:r for r in rows if int(r['columns'])==c}
            for k in ['requests','useful_updates','visits','serial_slots','stagger_slots']:
                self.assertEqual(int(group['pooled'][k]),int(group['code'][k])+int(group['conv'][k]))
            self.assertEqual(int(group['pooled']['requests']),28185)


if __name__=='__main__':
    unittest.main()
