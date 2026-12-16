"""Paired bandwidth calendars for equal PE-area four- and eight-lane arrays.

One job starts at time zero. Each counterfactual sees the same exogenous
calendar, including idle periods. No policy can look up a future state.
The first-KV selector uses only the completion of its own compulsory load.
See experimental/width-bursts.md for protocol and limits.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from math import log1p
from random import Random
import xml.etree.ElementTree as ET

from adaptive_prefill import NAMES, SELECT, simulate
from experiment_contention import JobChannel, select
from experiment_probe import threshold
from experiment_width import Array, H, NS, OUT, read, write

DEST = OUT / 'bursts'
LENGTHS = (512, 1024, 1280, 1536, 1792, 1920, 2048, 2049, 2175, 2176, 3072, 4096, 8192)
MEAN_RUN_PAIRS = (32768, 524288, 8388608)
PERIODS = (8190, 131070, 2097150, 33554430)
RATES = (128, 224, 320, 416, 512)
LOW, HIGH = 128, 512
BASE_SEED = 20261215
RESAMPLES = 2000


class Trace:
    """Lazy two-state Markov process with geometric runs in integer cycles.

    A replicate picks its initial state by stratum. The residual dwell has
    the same law as a fresh run because the geometric law is memoryless.
    All clients share the same knots, irrespective of access order.
    """
    def __init__(self, pair, low_quarters, seed, start_low):
        if pair < 8 or pair % 4 or low_quarters not in (1, 2, 3):
            raise ValueError('need integer run means >= 2 and duty in quarters')
        self.rng = Random(seed)
        self.rates = (LOW, HIGH) if start_low else (HIGH, LOW)
        self.log_survival = {LOW: log1p(-4/(pair*low_quarters)),
                             HIGH: log1p(-4/(pair*(4-low_quarters)))}
        self.starts = [0]
        self.cumulative = [0]
        self.extend()

    def extend(self):
        rate = self.rates[(len(self.starts)-1) % 2]
        duration = 1 + int(log1p(-self.rng.random()) / self.log_survival[rate])
        self.starts.append(self.starts[-1] + duration)
        self.cumulative.append(self.cumulative[-1] + duration*rate)

    def prefix(self, t):
        if t < 0:
            raise ValueError('history before the job is unavailable')
        while self.starts[-1] < t:
            self.extend()
        k = bisect_right(self.starts, t)-1
        return self.cumulative[k] + (t-self.starts[k])*self.rates[k % 2]


class BurstChannel(JobChannel):
    """VariableDram row and turnaround rules on an aperiodic trace."""
    def __init__(self, m, calendar, cost=0):
        super().__init__(m, 2, 0, cost)
        self.calendar = calendar
        self.run = 0

    def _prefix(self, t):
        return self.calendar.prefix(t)

    def _data(self, time, size):
        # Requests are monotone per channel. Advance through skipped runs
        # and split a transfer at each intervening rate change.
        start = time
        c = self.calendar
        k = self.run
        while True:
            while k+1 >= len(c.starts):
                c.extend()
            stop = c.starts[k+1]
            if time >= stop:
                k += 1
                continue
            rate = c.rates[k % 2]
            span = (size + rate - 1)//rate
            if time + span <= stop:
                self.data_capacity += span*rate
                self.data_cycles += time+span-start
                self.run = k
                return time+span
            delivered = (stop-time)*rate
            self.data_capacity += delivered
            size -= delivered
            time = stop
            k += 1


@dataclass(frozen=True)
class Condition:
    family: str
    scale: int
    low_quarters: int
    trial: int
    seed: int = 0
    phase: int = 0

    def trace(self):
        if self.family == 'markov':
            return Trace(self.scale, self.low_quarters, self.seed, self.trial % 4 < self.low_quarters)
        return None

    def channel(self, m, trace, cost=0):
        if self.family == 'markov':
            return BurstChannel(m, trace, cost)
        if self.family == 'periodic':
            return JobChannel(m, self.scale, self.phase, cost)
        # These fixed controls use the same row and turn penalties as the
        # changing-rate channels. Setting low == high makes phase irrelevant.
        channel = JobChannel(m, 2, 0, cost)
        channel.low = channel.high = channel.bandwidth = self.scale
        channel.period_bytes = 2*self.scale
        return channel


def conditions(trials):
    if trials < 8 or trials % 8:
        raise ValueError('trials must be a positive multiple of eight')
    for rate in RATES:
        yield Condition('constant', rate, 0, 0)
    for period in PERIODS:
        for i in range(8):
            yield Condition('periodic', period, 2, i, phase=(2*i+1)*period//16)
    for i, pair in enumerate(MEAN_RUN_PAIRS):
        for low in (1,2,3):
            for j in range(trials):
                yield Condition('markov', pair, low, j, BASE_SEED + i*100000 + low*10000 + j)


def geometry():
    # Match the flat cell accounting from experiment_column_tradeoff.py.
    mapped = {r['design']:r for r in read(OUT/'mapped.csv')}
    footprint = {k:round(float(mapped[k]['area_um2'])*1000) for k in ('c4','c8')}
    cap = footprint['c8']*H*256
    designs = {}
    for k, area in footprint.items():
        cols = cap//(area*H)
        ii = int(mapped[k]['interval'])
        assert (cols,ii) == {'c4':(435,115), 'c8':(256,71)}[k]
        assert cols*area*H <= cap < (cols+1)*area*H
        assert float(mapped[k]['period_ns']) <= NS
        designs[k] = (cols,ii)
    return designs


def evaluate(m, condition, trace):
    def replay(policy, cost=0):
        bus = condition.channel(m, trace, cost)
        r = simulate(m, policy, dram=bus)
        assert r['dram_bytes'] <= bus.data_capacity <= bus.capacity(0, r['cycles'])
        assert bus.data_cycles + bus.row_misses*m.open_cycles + bus.turns*m.turn_cycles == bus.busy_cycles
        return r, bus.observed

    spill, observed = replay(0)
    group, g = replay(1)
    hybrid, h = replay(2)
    assert observed == g == h
    predicted = LOW if observed > threshold(m) else HIGH
    policy = select(m, predicted)
    probe, p = replay(policy, SELECT)
    assert observed == p
    assert probe['dram_bytes'] == (spill,group,hybrid)[policy]['dram_bytes']
    return dict(spill=spill['cycles'], group=group['cycles'], hybrid=hybrid['cycles'],
                probe=probe['cycles'], selected=NAMES[policy], observed=observed,
                spill_bytes=spill['dram_bytes'], group_bytes=group['dram_bytes'],
                spill_busy=spill['dram_busy'], spill_tiles=spill['tiles'],
                spill_freezes=spill['freeze_cycles'])


def evaluate_trace(task):
    designs, condition, lengths = task
    trace = condition.trace()
    if trace is not None:
        first_rate, first_switch = trace.rates[0], trace.starts[1]
    elif condition.family == 'periodic':
        half = condition.scale//2
        first_rate = LOW if condition.phase < half else HIGH
        first_switch = half - condition.phase%half
    else:
        first_rate, first_switch = condition.scale, ''
    rows = []
    for t in lengths:
        row = dict(**vars(condition),tokens=t, first_rate=first_rate, first_switch=first_switch)
        for k,(cols,ii) in designs.items():
            m = Array(tokens=t, cols=cols, heads=H, macs=int(k[1:]), bandwidth=HIGH,
                      carry_mib=8, banks=16, upper=ii)
            assert m.ii == ii
            sample = evaluate(m,condition,trace)
            row.update({k+'_'+field:val for field,val in sample.items()})
        rows.append(row)
    return rows


def sweep(trials, jobs):
    DEST.mkdir(parents=True, exist_ok=True)
    designs = geometry()
    specs = list(conditions(trials))
    tasks = [(designs, c, LENGTHS) for c in specs]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for i,chunk in enumerate(workers.map(evaluate_trace, tasks),1):
            rows.extend(chunk)
            if i % 8 == 0 or i == len(tasks):
                print(f'{i}/{len(tasks)} calendars, {len(rows)} paired jobs', flush=True)
            if i == len(tasks) or i == 37 or i % 48 == 0:
                write(DEST/'jobs.csv',rows)
    assert len(rows) == len(specs)*len(LENGTHS)


def compare(part):
    """Ratios use total C8 cycles divided by total C4 cycles on matched jobs."""
    def cost(k, name, rows):
        return sum(int(r[k+'_'+name]) for r in rows)

    def winner(k, rows):
        return min(NAMES,key=lambda p:cost(k,p,rows))

    statics = {k:winner(k,part) for k in ('c4','c8')}
    result = dict(cases=len(part), c4_policy=statics['c4'], c8_policy=statics['c8'])
    for k in ('c4','c8'):
        for p in (*NAMES,'probe'):
            result[k+'_'+p] = cost(k,p,part)
        result[k+'_static'] = cost(k,statics[k],part)
        result[k+'_oracle'] = sum(min(int(r[k+'_'+p]) for p in NAMES) for r in part)
        result[k+'_probe_saving_pct'] = 100*(1-result[k+'_probe']/result[k+'_static'])
        result[k+'_spill_bytes'] = int(part[0][k+'_spill_bytes']) if len({r['tokens'] for r in part})==1 else ''
        result[k+'_spill_busy_frac'] = cost(k,'spill_busy',part)/result[k+'_spill']
    for p in (*NAMES,'probe','static','oracle'):
        result[p+'_ratio'] = result['c8_'+p]/result['c4_'+p]
    # Pairwise variability under the winning static policy of each design.
    ratios = sorted(int(r['c8_'+statics['c8']])/int(r['c4_'+statics['c4']]) for r in part)
    result.update(c4_wins=sum(v>1 for v in ratios), ties=ratios.count(1.0),
                  ratio_min=ratios[0],ratio_max=ratios[-1],
                  probe_disagreements=sum(r['c4_selected']!=r['c8_selected'] for r in part))
    if part[0]['family']=='markov':
        # Within each duty and mean duration, the trial halves have identical
        # starting-state counts. Never choose a policy on its own test jobs.
        midpoint = (max(int(r['trial']) for r in part)+1)//2
        train = [r for r in part if int(r['trial']) < midpoint]
        test = [r for r in part if int(r['trial']) >= midpoint]
        assert len(train)==len(test)
        for k in ('c4','c8'):
            p = winner(k,train)
            result[k+'_train_policy'] = p
            result[k+'_test_cycles'] = cost(k,p,test)
            result[k+'_test_probe'] = cost(k,'probe',test)
        result['test_ratio'] = result['c8_test_cycles']/result['c4_test_cycles']
        result['test_probe_ratio'] = result['c8_test_probe']/result['c4_test_probe']
    else:
        for k in ('c4_train_policy','c4_test_cycles','c4_test_probe','c8_train_policy',
                  'c8_test_cycles','c8_test_probe','test_ratio','test_probe_ratio'):
            result[k] = ''
    return result


@lru_cache(None)
def resamples(slow, fast):
    """Use identical paired resample indices for each prompt length."""
    rng = Random(BASE_SEED + 1)
    return [rng.choices(slow,k=len(slow)) + rng.choices(fast,k=len(fast))
            for _ in range(RESAMPLES)]


def sensitivity(part):
    """Stratified, paired bootstrap of the best fixed C8 / C4 ratio.

    Reselect the fixed policy for each design on every draw. These are
    descriptive quantiles of a small sample, not simultaneous coverage.
    """
    if part[0]['family'] != 'markov':
        return dict(resample_p025='',resample_p975='')
    slow = tuple(i for i,r in enumerate(part) if int(r['first_rate']) == LOW)
    fast = tuple(i for i,r in enumerate(part) if int(r['first_rate']) == HIGH)
    assert len(slow)+len(fast)==len(part) and slow and fast
    costs = {k:[[int(r[k+'_'+p]) for r in part] for p in NAMES] for k in ('c4','c8')}

    def best(k, idx):
        return min(sum(c[i] for i in idx) for c in costs[k])

    values = sorted(best('c8', idx)/best('c4', idx) for idx in resamples(slow,fast))
    return dict(resample_p025=values[RESAMPLES//40-1],
                resample_p975=values[RESAMPLES*39//40-1])


def raw_exposure(part, cell):
    """Mean raw capacity from launch to best-fixed completion, including idle."""
    raw = dict(c4=0,c8=0)
    for r in part:
        condition = Condition(r['family'], *[int(r[k]) for k in
                               ('scale','low_quarters','trial','seed','phase')])
        bus = condition.channel(Array(),condition.trace())
        for k in raw:
            raw[k] += bus.capacity(0,int(r[k+'_'+cell[k+'_policy']]))
    return {k+'_raw_mean':v/cell[k+'_static'] for k,v in raw.items()}


def draw_matrix(cells):
    """One cell per fixed-policy crossover measurement, using no plot library."""
    lookup = {(r['family'],r['scale'],r['low_quarters'],r['tokens']):r for r in cells}
    if len(lookup)!=18*len(LENGTHS):
        return
    svg = ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1210',height='924',
                     viewBox='0 0 1210 924',role='img')
    ET.SubElement(svg,'title').text='Matched prefill latency under different memory schedules'
    ink = '#23384a'

    def rect(x,y,w,h,fill):
        ET.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=fill)

    def label(x,y,text,size=15,strong=False,color=ink,anchor='start'):
        attrs = {'font-family':'Segoe UI, Arial, sans-serif', 'font-size':str(size),
                 'font-weight':'700' if strong else '400', 'text-anchor':anchor}
        ET.SubElement(svg,'text', x=str(x), y=str(y),fill=color,**attrs).text = text

    rect(0,0,1210,924,'#ffffff')
    label(32,42,'Which array finishes prefill first?',29,True)
    label(32,74,'Eight-lane cycles divided by four-lane cycles  ·  Best fixed policy for each design and condition',18)
    for x,c,n in [(32,'#d69b55','Below 0.98 favors eight lanes'),(374,'#e9eef3','0.98 to 1.02 is close'),
                  (665,'#5ebba0','Above 1.02 favors four lanes')]:
        rect(x,94,19,16,c)
        label(x+26,108,n)
    left,step = 265,70
    label(32,147,'Prompt length in tokens',15,True)
    for i,t in enumerate(LENGTHS):
        label(left+step*i+34,147,f'{t:,}',14,True,anchor='middle')

    def section(y,title,rows):
        label(32,y,title,16,True)
        for j,(family,scale,q,name) in enumerate(rows):
            top = y+12+33*j
            label(32,top+21,name)
            for i,t in enumerate(LENGTHS):
                row = lookup[family,scale,q,t]
                r = row['static_ratio']
                color,fg = (('#aa5d18','white') if r < .9 else ('#f9dfbf',ink) if r < .98
                            else ('#e9eef3',ink) if r <= 1.02 else ('#c4ebdf',ink) if r < 1.2
                            else ('#126656','white'))
                rect(left+i*step,top,68,31,color)
                label(left+i*step+34,top+21,f'{r:.2f}',15,True,fg,'middle')

    section(180,'Constant service', [('constant',b,0,f'{b} B/cycle') for b in RATES])
    section(390,'Periodic  ·  Half the time at 128 B/cycle and half at 512 B/cycle',
            [('periodic',p,2,f'{p:,} cycles') for p in PERIODS])
    section(568,'Random bursts  ·  Slow-state share and expected duration of a slow and fast run together',
            [('markov',s,q,f'{25*q}%   /   {s:,} cycles') for q in (1,2,3) for s in MEAN_RUN_PAIRS])
    label(32,907,'Synthetic data  ·  435 four-lane columns versus 256 eight-lane columns  ·  Same PE cell-area budget and 5 ns clock',14)
    ET.ElementTree(svg).write(DEST/'comparison.svg',encoding='utf-8',xml_declaration=True)


def summarize(rows):
    by_cell = defaultdict(list)
    by_duty = defaultdict(list)
    by_profile = defaultdict(list)
    controls = {}
    for r in rows:
        family = r['family']
        scale,q,t = map(int,(r['scale'],r['low_quarters'],r['tokens']))
        by_cell[family,scale,q,t].append(r)
        if family=='markov':
            by_duty[q,t].append(r)
            by_profile[scale,q].append(r)
        if family=='constant':
            controls[scale,t] = compare([r])
    cells = []
    for (family,scale,q,t),part in by_cell.items():
        mean = scale if family=='constant' else HIGH-(HIGH-LOW)*q//4
        row = dict(family=family,scale=scale,low_quarters=q,tokens=t,nominal_mean=mean,
                   **compare(part),**sensitivity(part))
        row.update(raw_exposure(part,row))
        row['mean_rate_static_ratio'] = controls[mean,t]['static_ratio']
        row['mean_winner_reversed'] = int((row['static_ratio']-1)*(row['mean_rate_static_ratio']-1)<0)
        cells.append(row)
    write(DEST/'summary.csv',cells)
    draw_matrix(cells)
    if by_duty:
        duty_rows = [dict(low_quarters=q,tokens=t,**compare(part))
                     for (q,t),part in by_duty.items()]
        write(DEST/'duty.csv',duty_rows)
        profiles = [dict(scale=s,low_quarters=q,**compare(part))
                    for (s,q),part in by_profile.items()]
        write(DEST/'workloads.csv',profiles)
    for key in dict.fromkeys((r['family'],r['scale'],r['low_quarters']) for r in cells):
        part = [r for r in cells if (r['family'],r['scale'],r['low_quarters'])==key]
        print(key, 'C4 wins under own fixed policies at',
              [r['tokens'] for r in part if r['static_ratio']>1], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--trials',type=int,default=16)
    cli.add_argument('--jobs',type=int,default=2,choices=(1,2))
    cli.add_argument('--summarize-only',action='store_true')
    args = cli.parse_args()
    if not args.summarize_only:
        sweep(args.trials,args.jobs)
    summarize(read(DEST/'jobs.csv'))
