"""Estimate mapped paths at Nangate typical. See timing.md for assumptions."""

import argparse
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from pathlib import Path
from typing import NamedTuple


def groups(text, key):
    """Extract named Liberty blocks, with balanced braces, in the supported library."""
    for m in re.finditer(r'\b' + key + r'\s*\(\s*([^)]*?)\s*\)\s*\{', text):
        level = 1
        for edge in re.compile(r'[{}]').finditer(text, m.end()):
            level += 1 if edge[0] == '{' else -1
            if not level:
                yield m[1].strip('"'), text[m.end():edge.start()]
                break
        else:
            raise ValueError(f'Unclosed {key} block')


def attr(text, name, default=None):
    m = re.search(r'\b' + name + r'\s*:\s*([^;]+);', text)
    return m[1].strip().strip('"') if m else default


def numbers(text, key):
    contents = re.search(r'\b' + key + r'\s*\(([^)]*)\)', text)[1]
    return tuple(map(float, re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?', contents)))


def table(block, name, template):
    [(kind, values)] = groups(block, name)
    if kind != template:
        raise ValueError(f'Unsupported {name} table {kind}')
    x, y, z = (numbers(values, field) for field in ('index_1', 'index_2', 'values'))
    if len(x) * len(y) != len(z) or min(len(x), len(y)) < 2:
        raise ValueError(f'Invalid {name} table dimensions')
    return x, y, z


def interpolate(lut, x, y, counter, setup=False):
    """Bilinear lookup with clamped boundary values. Return value and clamp flag."""
    xs, ys, z = lut
    clipped = False
    counter['lookups'] += 1
    if x < xs[0] or x > xs[-1]:
        counter['slew_low' if x < xs[0] else 'slew_high'] += 1
        x = max(xs[0], min(xs[-1], x))
        clipped = True
    if y < ys[0] or y > ys[-1]:
        counter[('clock' if setup else 'load') + ('_low' if y < ys[0] else '_high')] += 1
        y = max(ys[0], min(ys[-1], y))
        clipped = True
    if clipped:
        counter['clipped_lookups'] += 1
    i = min(len(xs) - 2, bisect_right(xs, x) - 1)
    j = min(len(ys) - 2, bisect_right(ys, y) - 1)
    u = (x - xs[i]) / (xs[i+1] - xs[i])
    v = (y - ys[j]) / (ys[j+1] - ys[j])
    base = i * len(ys) + j
    lo = z[base] * (1-v) + z[base+1] * v
    hi = z[base+len(ys)] * (1-v) + z[base+len(ys)+1] * v
    return lo * (1-u) + hi * u, clipped


def library(file, required):
    data = re.sub(r'/\*.*?\*/', '', file.read_text(encoding='utf8'), flags=re.S)
    if attr(data, 'time_unit') != '1ns' or 'capacitive_load_unit(1,ff)' not in ''.join(data.split()):
        raise ValueError('Expected 1 ns and 1 fF library units')
    templates = dict(groups(data, 'lu_table_template'))
    for kind, axes in [('Timing_7_7', ('input_net_transition','total_output_net_capacitance')),
                       ('Setup_3_3', ('constrained_pin_transition','related_pin_transition'))]:
        if tuple(attr(templates[kind], f'variable_{k}') for k in (1, 2)) != axes:
            raise ValueError(f'Unexpected axis order for {kind}')
    cells = {}
    for name, body in groups(data, 'cell'):
        if name not in required:
            continue
        inputs, outputs, constraints = {}, {}, {}
        flop = name in ('DFF_X1', 'DFF_X2')
        for pin, detail in groups(body, 'pin'):
            if attr(detail, 'direction') == 'input':
                inputs[pin] = float(attr(detail, 'capacitance'))
                for _, arc in groups(detail, 'timing'):
                    if attr(arc, 'timing_type') == 'setup_rising' and attr(arc, 'related_pin') == 'CK':
                        constraints[pin] = [table(arc, t+'_constraint', 'Setup_3_3')
                                            for t in ('rise','fall')]
                continue
            arcs = []
            for _, arc in groups(detail, 'timing'):
                kind = attr(arc, 'timing_type', 'combinational')
                if kind != ('rising_edge' if flop else 'combinational'):
                    raise ValueError(f'Unsupported {name}.{pin} arc {kind}')
                src = attr(arc, 'related_pin')
                sense = attr(arc, 'timing_sense', 'non_unate')
                if sense not in ('positive_unate', 'negative_unate', 'non_unate'):
                    raise ValueError(f'Unsupported {sense}')
                if flop and src != 'CK':
                    raise ValueError(f'Unsupported launch pin {name}.{src}')
                arcs.append((src, sense, [(table(arc, 'cell_'+t, 'Timing_7_7'),
                                          table(arc, t+'_transition', 'Timing_7_7'))
                                         for t in ('rise','fall')]))
            if not arcs:
                raise ValueError(f'Missing arcs for {name}.{pin}')
            outputs[pin] = (float(attr(detail, 'max_capacitance', 'inf')), arcs)
        if flop and 'D' not in constraints:
            raise ValueError(f'No setup arc for {name}')
        cells[name] = (inputs, outputs, constraints)
    if missing := required - cells.keys():
        raise ValueError(f'Unsupported cell types: {sorted(missing)}')
    return cells


def read_top(path):
    # Some Yosys stdout captures contain log messages before the object.
    text = path.read_text(encoding='utf-8-sig')
    match = re.search(r'\{\s*"(?:creator|modules)"\s*:', text)
    if not match:
        raise ValueError(f'No Yosys JSON in {path}')
    modules = json.JSONDecoder().raw_decode(text, match.start())[0]['modules']
    real = [(n, m) for n, m in modules.items()
            if int(m.get('attributes', {}).get('blackbox', 0)) == 0]
    tops = [(n, m) for n, m in real if int(m.get('attributes', {}).get('top', 0))]
    [(name, top)] = tops or real
    return name, top


class Arrival(NamedTuple):
    time: float
    slew: float
    start: str
    depth: int
    clkq: float
    clipped: int


def analyze(lib_path, path, load_ff=5.0, slew_ps=30.0, *, netlist=None, extra_loads=None):
    if not all(math.isfinite(v) and v >= 0 for v in (load_ff, slew_ps)):
        raise ValueError('Load and slew must be finite and nonnegative')
    slew = slew_ps / 1000
    name, top = read_top(path) if netlist is None else netlist
    cells = {n:c for n,c in top['cells'].items() if c['type'] != '$scopeinfo'}
    lib = library(lib_path, {c['type'] for c in cells.values()})
    drivers, arrivals, sinks, seq = {}, {}, [], []
    loads = defaultdict(float)
    if extra_loads is not None:
        if not all(math.isfinite(v) and v>=0 for v in extra_loads.values()):
            raise ValueError('Invalid additional pin capacitance')
        loads.update(extra_loads)
    graph = TopologicalSorter()
    clocks = set()
    for port, spec in top['ports'].items():
        for i, bit in enumerate(spec['bits']):
            label = f'{port}[{i}]'
            if spec['direction'] == 'input':
                arrivals[bit] = {('input', d):Arrival(0, slew, label, 0, 0, 0) for d in (0,1)}
            elif spec['direction'] == 'output':
                loads[bit] += load_ff
                sinks.append((label, bit, None))
            else:
                raise ValueError(f'Unsupported port {port}')
    for inst, cell in cells.items():
        inputs, outputs, setup = lib[cell['type']]
        pins = {}
        for pin, bits in cell['connections'].items():
            if not bits and pin in outputs:
                continue
            if len(bits) != 1 or pin not in inputs.keys() | outputs.keys():
                raise ValueError(f'Unsupported connection on {inst}.{pin}')
            if isinstance(bits[0], str) and bits[0] not in ('0', '1'):
                raise ValueError(f'Unknown logic value on {inst}.{pin}')
            pins[pin] = bits[0]
        for pin, cap in inputs.items():
            loads[pins[pin]] += cap
        if setup:
            clocks.add(pins['CK'])
            seq.append((inst+'.D', pins['D'], setup['D']))
        for pin, (limit, arcs) in outputs.items():
            if pin not in pins:
                continue
            bit = pins[pin]
            if bit in drivers or bit in arrivals:
                raise ValueError(f'Multiple drivers for net {bit}')
            drivers[bit] = (inst+'.'+pin, pins, arcs, limit, bool(setup))
            deps = [] if setup else [pins[src] for src, _, _ in arcs]
            graph.add(bit, *deps)
    if extra_loads is not None and not extra_loads.keys() <= drivers.keys():
        raise ValueError('External replication load without a driver')
    if len(clocks) > 1 or not clocks.issubset(arrivals):
        raise ValueError('Require a single direct primary clock')

    counters = Counter(lookups=0, clipped_lookups=0, max_cap_exceeded=0, unsupported=0)
    violations = []
    clock = {('register', 0):Arrival(0, slew, '', 0, 0, 0)}
    for bit in graph.static_order():
        if bit in arrivals or isinstance(bit, str):
            continue
        label, pins, arcs, limit, flop = drivers[bit]
        best = arrivals[bit] = {}
        if bit not in loads:
            continue  # Unused outputs, typically QN.
        cap = loads[bit]
        if cap > limit:
            counters['max_cap_exceeded'] += 1
            violations.append(dict(driver=label, net=bit, load_ff=cap, limit_ff=limit))
        for src, sense, pair in arcs:
            feeding = clock if flop else arrivals.get(pins[src], {})
            for (origin, incoming), prior in feeding.items():
                for d, (delay, transition) in enumerate(pair):
                    if not flop and sense != 'non_unate' and (incoming ^ d) != (sense == 'negative_unate'):
                        continue
                    latency, c1 = interpolate(delay, prior.slew, cap, counters)
                    arrival = prior.time + latency
                    key = (origin, d)
                    if key in best and best[key].time >= arrival:
                        continue
                    out_slew, c2 = interpolate(transition, prior.slew, cap, counters)
                    best[key] = Arrival(arrival, out_slew, label if flop else prior.start,
                                        0 if flop else prior.depth+1, latency if flop else prior.clkq,
                                        prior.clipped + int(c1 or c2))

    paths = {a+'_to_'+b:None for a in ('register','input') for b in ('register','output')}
    coverage = Counter()
    for label, bit, constraint in seq+sinks:
        group = 'register' if constraint else 'output'
        if isinstance(bit, int) and bit not in arrivals:
            raise ValueError(f'Undriven sink {label}')
        seen = set()
        for (origin, d), prior in arrivals.get(bit, {}).items():
            category = origin+'_to_'+group
            seen.add(category)
            setup, clipped = (interpolate(constraint[d], prior.slew, slew, counters, True)
                              if constraint else (0, False))
            total = prior.time + setup
            if paths[category] is None or total > paths[category]['delay_ns']:
                paths[category] = dict(delay_ns=total, clock_q_ns=prior.clkq,
                                       logic_ns=prior.time-prior.clkq, setup_ns=setup,
                                       launch=prior.start, endpoint=label, edge=('rise','fall')[d],
                                       gates=prior.depth, clipped_stages=prior.clipped+int(clipped))
        coverage.update(seen)
        if not seen:
            counters['unreached_'+group] += 1
    return dict(top=name, cells=len(cells), registers=len(seq), outputs=len(sinks),
                load_ff=load_ff, slew_ps=slew_ps, paths=paths, covered_endpoints=coverage,
                counts=counters, capacitance_violations=violations)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('liberty', type=Path)
    parser.add_argument('netlist', type=Path)
    parser.add_argument('--load-ff', type=float, default=5.0)
    parser.add_argument('--slew-ps', type=float, default=30.0)
    args = parser.parse_args()
    print(json.dumps(analyze(args.liberty, args.netlist, args.load_ff, args.slew_ps), indent=2))
