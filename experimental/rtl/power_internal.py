"""Cell-internal dynamic sensitivity on mapped PE traces. See internal-power.md."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import math
import os
import re

# Small vector operations need no threaded BLAS.
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from power_internal_lib import LogicPlan, propagated_slews, read_arcs, select
from power_pe import GatePE, OUT, ROOT, estimate, exercise, read_power_lib, read_top


DEST = OUT / 'internal'
SAMPLES = [(6,2323), (24,2178)]
SLEWS = [30, 15, 60]


class Recorder(GatePE):
    def record(self, cycles):
        self.history = np.empty((1 + cycles, self.previous.size), np.uint8)

    def tick(self, measure=True, **kwargs):
        # previous is the last settled vector, before the sequential edge.
        if measure and self.cycles == 0:
            self.history[0] = self.previous
        outputs = super().tick(measure, **kwargs)
        if measure:
            self.history[self.cycles] = self.previous
        return outputs


def agree(model, row, expected):
    if expected:
        for k,v in row.items():
            if k not in ('design','max_abs_error') and not math.isclose(float(v), float(expected[k]), rel_tol=1e-10):
                raise ValueError(f'Previous trace mismatch {k}: {v} versus {expected[k]}')
    if row['keys'] == 6:
        with gzip.open(OUT / (row['design']+'_activity.csv.gz'), 'rt', newline='') as f:
            for bit, net in zip(model.driven, csv.DictReader(f), strict=True):
                rises = model.cycles if bit == model.clk else model.rises[bit]
                changes = 2*model.cycles if bit == model.clk else model.toggles[bit]
                if (bit, rises, changes) != tuple(int(net[k]) for k in ('bit','rises','toggles')):
                    raise ValueError(f'Net activity mismatch on {bit}')


def add_energy(stats, count, values, clipped_x, clipped_y, conditional, falling):
    """Signed table values are retained, including negative D-pin contributions."""
    stats['events'] += float(count.sum())
    stats['rise'] += float(count.sum()) * (not falling)
    stats['conditional'] += float(count.sum()) * conditional
    stats['slew_clips'] += float(count[clipped_x].sum())
    stats['load_clips'] += float(count[clipped_y].sum())
    stats['energy_fj'] += float((count * values).sum())
    stats['negative_fj'] += float((count * np.minimum(values, 0)).sum())


def packed_transitions(history, con, plan):
    """Build sparse histograms of changed outputs and their input vectors."""
    outs = con[plan.output]
    n = len(plan.inputs)
    stride = max(1, 2_000_000 // history.shape[1])
    for start in range(0,len(outs),stride):
        y = history[outs[start:start+stride]]
        i, t = np.nonzero(y[:, :-1] != y[:, 1:])
        if not i.size:
            continue
        i += start
        old, new = np.zeros(i.size,np.int32), np.zeros(i.size,np.int32)
        for j,p in enumerate(plan.inputs):
            net = con[p][i]
            old |= history[net,t].astype(np.int32) << j
            new |= history[net,t+1].astype(np.int32) << j
        if not (np.array_equal(y[i-start,t], plan.truth[old])
                and np.array_equal(y[i-start,t+1], plan.truth[new])):
            raise ValueError('Mapped gate violated its truth table')
        labels, counts = np.unique((i << (2*n)) + (old << n) + new, return_counts=True)
        yield labels >> (2*n), labels % (1 << (2*n)), counts


def arc_cache(plan, arcs, con, slew, caps):
    """Per-instance per-arc LUT. A related input edge indexes its own slew."""
    shape = (len(arcs), 2, 2, len(con[plan.output]))
    energy = np.empty(shape)
    clips = np.empty(shape, bool), np.empty(shape, bool)
    outputs = caps[con[plan.output]]
    for k, arc in enumerate(arcs):
        for i in (0,1):
            x = slew[con[arc.related],i]
            for j, table in enumerate(arc.tables):
                energy[k,i,j], clips[0][k,i,j], clips[1][k,i,j] = table.at(x, outputs)
    return energy, *clips


def combinational(plan, arcs, con, caps, history, slews):
    caches = {ps:arc_cache(plan, arcs, con, slew, caps) for ps,slew in slews.items()}
    results = {ps:Counter() for ps in slews}
    conditional = np.array([a.when is not None for a in arcs])
    for cell, pair, count in packed_transitions(history,con,plan):
        offset = plan.start[pair]
        choices = plan.start[pair+1] - offset
        if np.any(choices == 0):
            raise ValueError('Output transition without sensitized arc')
        groups = np.cumsum(choices)-choices
        idx = np.arange(int(choices.sum())) + np.repeat(offset-groups, choices)
        k = plan.arc[idx]
        key = (k, plan.in_edge[idx], plan.out_edge[idx], np.repeat(cell, choices))
        weight = plan.weight[idx] * np.repeat(count, choices)
        for ps, (cache, cx, cy) in caches.items():
            stats = results[ps]
            energy = cache[key]
            stats['events'] += int(count.sum())
            stats['ambiguous'] += int(count[choices>1].sum())
            stats['rise'] += float(weight[plan.out_edge[idx]==0].sum())
            stats['conditional'] += float(weight[conditional[k]].sum())
            stats['slew_clips'] += float(weight[cx[key]].sum())
            stats['load_clips'] += float(weight[cy[key]].sum())
            stats['negative_fj'] += float((weight*np.minimum(energy,0)).sum())
            stats['energy_fj'] += float((weight*energy).sum())
            stats['min_fj'] += float((count*np.minimum.reduceat(energy,groups)).sum())
            stats['max_fj'] += float((count*np.maximum.reduceat(energy,groups)).sum())
    return results


def register_events(arcs, q, d, next_d, early):
    """One clock period, old Q=q, sampled D=d. New Q=d. Edge 0 is rising."""
    state = dict(CK=0, D=d, Q=q, QN=1-q)
    yield 'CK', select(arcs, 'CK', None, state), 0
    if q != d:
        yield 'Q', select(arcs, 'Q', 'CK', state), q
        yield 'QN', select(arcs, 'QN', 'CK', state), 1-q
    state.update(CK=1, Q=d, QN=1-d)
    if early and d != next_d:
        yield 'D', select(arcs, 'D', None, state), d
        state['D'] = next_d
    yield 'CK', select(arcs, 'CK', None, state), 1
    if not early and d != next_d:
        state['CK'] = 0
        yield 'D', select(arcs, 'D', None, state), d


def sequential(arcs, con, caps, history, slews):
    d = history[con['D']]
    q = history[con['Q']]
    if not np.array_equal(d[:,:-1], q[:,1:]) or not np.array_equal(1-q,history[con['QN']]):
        raise ValueError('Register transfer mismatch')
    code = 4*q[:,:-1] + 2*d[:,:-1] + d[:,1:]
    result = {ps:defaultdict(Counter) for ps in slews}
    for value in range(8):
        counts = np.count_nonzero(code==value, axis=1)
        for early in (True,False):
            for pin,k,edge in register_events(arcs, value>>2, (value>>1)&1, value&1, early):
                output = pin in ('Q','QN')
                if output and not early:
                    continue  # both D timing scenarios share the same Q and QN events
                label = pin if output else pin+('_high' if early else '_low')
                related = 'CK' if output else pin
                load = caps[con[pin]] if output else 0.
                for ps,slew in slews.items():
                    values, cx, cy = arcs[k].tables[edge].at(slew[con[related],0 if output else edge], load)
                    stats = result[ps][label]
                    add_energy(stats, counts, values, cx, cy, arcs[k].when is not None, edge)
                    if output:
                        stats['no_load_fj'] += float((counts[load==0]*values[load==0]).sum())
    return result


def evaluate(instances, arcs, logic, caps, history, slews, meta):
    detail = []
    for name, group in instances.items():
        con = {p:np.array([pins[p] for pins in group]) for p in group[0]}
        if name.startswith('DFF_'):
            parts = sequential(arcs[name], con, caps, history, slews)
        else:
            comb = combinational(logic[name], arcs[name], con, caps, history, slews)
            parts = {ps:{'logic':counts} for ps,counts in comb.items()}
        for ps, rows in parts.items():
            for label, line in rows.items():
                values = {k:line[k] for k in ('events','rise','conditional','ambiguous','slew_clips',
                              'load_clips','energy_fj','negative_fj','min_fj','max_fj','no_load_fj')}
                if not all(math.isfinite(v) for v in values.values()):
                    raise ValueError(f'Nonfinite energy in {name}, {label}')
                detail.append(dict(**meta, slew_ps=ps, cell=name, instances=len(group), category=label, **values))
    return detail


def summarize(meta, ps, details, prior, pe, model_counts, numff):
    rows = [r for r in details if r['slew_ps']==ps]
    keys = meta['keys']
    def total(column='energy_fj', which=None):
        return sum(r[column] for r in rows if which is None or r['category'] in which)
    def pj(*categories, column='energy_fj'):
        return total(column,categories or None)/(1000*keys)
    if not (total('events',['CK_high']) == total('events',['CK_low']) == 2*numff*pe.cycles):
        raise ValueError('Clock event count mismatch')
    for column, expected in [('events',pe.toggles),('rise',pe.rises)]:
        measured = total(column,['logic','Q','QN'])
        target = int(expected.sum() - expected[list(pe.inputs)].sum())
        if not math.isclose(measured,target,abs_tol=1e-6):
            raise ValueError(f'{column} mismatch {measured} vs {target}')
    base = float(prior['subtotal_pj_per_key'])
    normal = ['logic','CK_high','D_high','Q','QN']
    ff = pj('Q','QN')
    early = pj('CK_high','D_high')
    late = pj('CK_low','D_low')
    logic = pj('logic')
    full = base+logic+early+ff
    return dict(**meta, slew_ps=ps, cycles_per_key=pe.cycles//keys, registers=numff,
                events=total('events',normal), rise=total('rise',normal),
                conditional=total('conditional',normal), ambiguous=total('ambiguous',normal),
                power_slew_clips=total('slew_clips',normal), power_load_clips=total('load_clips',normal),
                slew_table_clips=model_counts['clipped_lookups'],
                base_pj=base, logic_internal_pj=logic, ck_internal_pj=pj('CK_high'),
                data_internal_pj=pj('D_high'), output_internal_pj=ff, internal_pj=logic+early+ff,
                negative_pj=pj(*normal,column='negative_fj'), subtotal_pj=full,
                low_phase_pj=full+late-early,
                min_arc_pj=full+pj('logic',column='min_fj')-logic,
                max_arc_pj=full+pj('logic',column='max_fj')-logic,
                omit_unloaded_pj=full-pj('Q','QN',column='no_load_fj'),
                max_abs_error=prior['max_abs_error'])


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(design, save_linked=False):
    if not re.fullmatch('([bcw]|link|quiet)(1|2|4|8|16)',design):
        raise ValueError(design)
    DEST.mkdir(parents=True, exist_ok=True)
    linked = design.startswith(('link','quiet'))
    path = ROOT/'results'/('linked' if linked else 'width')/f'{design}_buffered.json'
    _, top = read_top(path)
    instances = defaultdict(list)
    for c in top['cells'].values():
        if c['type'] != '$scopeinfo':
            instances[c['type']].append({p:v[0] for p,v in c['connections'].items()})
    del top
    ff = sum(len(g) for k,g in instances.items() if k.startswith('DFF_'))
    voltage, lib = read_power_lib()
    arcs = read_arcs(set(instances))
    plans = {kind:LogicPlan(*lib[kind][1:],arcs[kind]) for kind in instances if not kind.startswith('DFF_')}
    if linked:
        from linked_power import exercise_link
        width = int(design.removeprefix('link').removeprefix('quiet'))
        cycles = 15 + 384//width + width
        period, load = 5., 5.
        source = path.parent/f'{design}_power.csv'
        baseline = {}
        if source.exists():
            with source.open(newline='') as f:
                baseline = {int(r['mask']):r for r in csv.DictReader(f)}
        cases = [(12,312,m,baseline.get(m)) for m in (0,1)]
    else:
        with (OUT/'estimates.csv').open(newline='') as f:
            first = next(r for r in csv.DictReader(f) if r['design']==design)
        with (OUT/'repeat.csv').open(newline='') as f:
            second = next((r for r in csv.DictReader(f) if r['design']==design), None)
        cycles = int(first['cycles_per_key'])
        period, load = float(first['period_ns']), float(first['output_load_ff'])
        cases = [(k,s,None,e) for (k,s),e in zip(SAMPLES,[first,second])]
    summaries, parts, slews, counts, source_rows = [], [], {}, {}, []
    for keys,seed,mask,expected in cases:
        meta = dict(design=design,keys=keys,seed=seed)
        if linked:
            meta['mask'] = mask
        model = Recorder(path,lib)
        model.record(keys*cycles)
        if not slews:
            caps = model.cap.copy()
            np.add.at(caps, model.outputs, load)
            for ps in SLEWS:
                slews[ps], counts[ps] = propagated_slews(instances, caps, model.inputs, ps)
        error = exercise_link(model, keys, seed, bool(mask)) if linked else exercise(model, keys,seed)
        if model.cycles != len(model.history)-1:
            raise ValueError('Unexpected cycle count')
        prior = []
        estimate(design,prior,model,keys,voltage,period,error,load)
        agree(model,prior[0],expected)
        if linked and save_linked:
            source_rows.append(dict(**prior[0],mask=mask,seed=seed))
            if len(source_rows)==2:
                for field in ('clock_pin_pj','leakage_pj'):
                    assert source_rows[0][field] == source_rows[1][field]
                write_csv(source,source_rows)
        history = np.ascontiguousarray(model.history.T)
        del model.history
        print(f'{design} {keys} keys: replay passed, evaluating arcs',flush=True)
        rows = evaluate(instances, arcs, plans, caps, history, slews, meta)
        del history
        for ps in SLEWS:
            summary = summarize(meta,ps,rows,prior[0],model,counts[ps],ff)
            print(design, keys, ps, round(summary['internal_pj'],3),round(summary['subtotal_pj'],3),flush=True)
            summaries.append(summary)
        parts.extend(rows)
        del model
        write_csv(DEST / (design+'_parts.csv'), parts)
        write_csv(DEST / (design+'.csv'), summaries)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('designs', nargs='*',default=['c4','c8','c16','c1'])
    cli.add_argument('--save-linked',action='store_true',help='Also write the linked_power.py baseline CSV')
    args = cli.parse_args()
    for name in args.designs:
        run(name,args.save_linked)
