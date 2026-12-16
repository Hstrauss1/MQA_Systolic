"""Strict subset of Nangate power and slew tables for the mapped attention PE."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from graphlib import TopologicalSorter
import re

import numpy as np

from liberty_paths import attr, groups, interpolate, library, numbers
from power_pe import LIB, gate_expression


@dataclass
class PowerTable:
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray

    @classmethod
    def parse(cls, arc, edge):
        [(template, block)] = groups(arc, edge + '_power')
        dims = {'scalar': 0, 'Hidden_power_7': 1, 'Power_7_7': 2}[template]
        x = np.array(numbers(block, 'index_1') if dims else [])
        y = np.array(numbers(block, 'index_2') if dims > 1 else [])
        values = np.array(numbers(block, 'values')).reshape(max(x.size, 1), max(y.size, 1))
        if not np.isfinite(values).all() or any(len(v) == 1 or np.any(np.diff(v) <= 0) for v in (x, y)):
            raise ValueError('Invalid table')
        return cls(x, y, values)

    def at(self, slew, load):
        """Vectorized interpolation. Return signed fJ and per-axis clamp flags."""
        def index(axis, data):
            v = np.clip(data, axis[0], axis[-1])
            i = np.clip(np.searchsorted(axis, v) - 1, 0, len(axis)-2)
            return i, (v-axis[i]) / (axis[i+1]-axis[i]), v != data

        x, y = np.broadcast_arrays(slew, load)
        none = np.zeros_like(x, dtype=bool)
        if not self.x.size:
            return np.full_like(x, self.values[0, 0], dtype=float), none, none
        i, u, cx = index(self.x, x)
        z = self.values
        if not self.y.size:
            return (1-u)*z[i, 0] + u*z[i+1, 0], cx, none
        j, v, cy = index(self.y, y)
        low = (1-v)*z[i, j] + v*z[i, j+1]
        high = (1-v)*z[i+1, j] + v*z[i+1, j+1]
        return (1-u)*low + u*high, cx, cy


@dataclass
class Arc:
    pin: str
    related: str
    when: str
    tables: tuple

    def enabled(self, state):
        if self.when is None:
            return True
        for term in self.when.split('&'):
            term = term.strip()
            if not re.fullmatch(r'!?[A-Z][A-Z0-9]*', term):
                raise ValueError(f'Unsupported condition {term}')
            if state[term.lstrip('!')] == term.startswith('!'):
                return False
        return True


def read_arcs(required):
    text = re.sub(r'/\*.*?\*/', '', LIB.read_text(encoding='utf8'), flags=re.S)
    if (attr(text, 'time_unit') != '1ns' or attr(text, 'voltage_unit') != '1V'
            or 'capacitive_load_unit(1,ff)' not in ''.join(text.split())
            or float(attr(text, 'nom_voltage')) != 1.1):
        raise ValueError('Only the Nangate45 1.1 V library is calibrated')
    templates = dict(groups(text, 'power_lut_template'))
    for template, second in [('Hidden_power_7', None), ('Power_7_7', 'total_output_net_capacitance')]:
        if (attr(templates[template], 'variable_1') != 'input_transition_time'
                or attr(templates[template], 'variable_2') != second):
            raise ValueError(f'Unsupported template {template}')
    cells = {}
    for kind, body in groups(text, 'cell'):
        if kind not in required:
            continue
        arcs = []
        for pin, detail in groups(body, 'pin'):
            for _, block in groups(detail, 'internal_power'):
                arcs.append(Arc(pin, attr(block, 'related_pin'), attr(block, 'when'),
                                tuple(PowerTable.parse(block, d) for d in ('rise', 'fall'))))
        if not arcs or len(arcs) != len(list(groups(body, 'internal_power'))):
            raise ValueError(f'Unexpected internal_power groups in {kind}')
        cells[kind] = arcs
    if required - cells.keys():
        raise ValueError(f'Missing cells {required-cells.keys()}')
    return cells


def select(arcs, pin, related, state):
    valid = [i for i, a in enumerate(arcs)
             if a.pin == pin and a.related == related and a.enabled(state)]
    if len(valid) != 1:
        raise ValueError(f'Found {len(valid)} arcs for {related} to {pin} with {state}')
    return valid[0]


class LogicPlan:
    """One charge per observed output transition, averaged across input orders."""

    def __init__(self, inputs, outputs, arcs):
        self.inputs = tuple(inputs)
        self.output, = outputs
        function = outputs[self.output]
        n = len(self.inputs)
        if not (1 <= n <= 6) or any(a.related not in inputs or a.pin != self.output for a in arcs):
            raise ValueError(f'Unsupported combinational cell {inputs} {outputs}')
        code = gate_expression(function, {p:i for i,p in enumerate(self.inputs)})
        # Same restricted, validated Boolean expression as the mapped simulator.
        logic = eval('lambda n: ('+code+') & 1', {'__builtins__': {}})
        states = [dict(zip(self.inputs, [(x >> j) & 1 for j in range(n)])) for x in range(1 << n)]
        self.truth = np.array([logic(tuple(s.values())) for s in states], dtype=np.uint8)
        # Match each single-input sensitization exactly once. Even unconditional
        # arcs are only eligible when that input actually changes the function.
        single = {}
        for x, state in enumerate(states):
            for j, pin in enumerate(self.inputs):
                y = x ^ (1 << j)
                if self.truth[x] != self.truth[y]:
                    k = select(arcs, self.output, pin, state)
                    single[x,y] = (k, j, state[pin], int(self.truth[x]))
        if set(k for k, *_ in single.values()) != set(range(len(arcs))):
            raise ValueError(f'Unreachable arcs for {function}')

        @lru_cache(None)
        def last(old, new):
            # Condition on the last input to move. If this move is invisible
            # at the output, recurse on the shorter list of pending changes.
            options = Counter()
            for j in range(n):
                if (old ^ new) & (1 << j):
                    prev = new ^ (1 << j)
                    if self.truth[prev] != self.truth[new]:
                        options[single[prev,new]] += 1.
                    else:
                        options.update(last(old, prev))
            return {key: v / (old ^ new).bit_count() for key, v in options.items()}

        # Record compressed (old, new) -> possible charged arcs.
        offsets, rows = [0], []
        for old in range(1 << n):
            for new in range(1 << n):
                if self.truth[old] != self.truth[new]:
                    options = last(old, new)
                    if abs(sum(options.values())-1.) > 1e-12:
                        raise ValueError('Internal event weights do not sum to 1')
                    for key, weight in options.items():
                        rows.append((*key, weight))
                offsets.append(len(rows))
        self.start = np.asarray(offsets, dtype=np.int32)
        self.arc, self.source, self.in_edge, self.out_edge = np.asarray(rows)[:, :4].astype(np.int32).T
        self.weight = np.asarray(rows)[:, 4]
        last.cache_clear()


def propagated_slews(instances, caps, primary, slew_ps):
    """Maximum NLDM output slew by net and direction. Rise=0 and fall=1."""
    timing = library(LIB, set(instances))
    graph, outputs = TopologicalSorter(), {}
    for kind, group in instances.items():
        _, pins, setup = timing[kind]
        for con in group:
            for pin, (_, arcs) in pins.items():
                dst = con[pin]
                sources = [(con[src], sense, pair) for src, sense, pair in arcs]
                outputs[dst] = (sources, bool(setup))
                graph.add(dst, *(src for src, _, _ in sources))
    slews = np.full((len(caps), 2), np.nan)
    slews[list(primary)] = slew_ps / 1000.
    counts = Counter()
    for dst in graph.static_order():
        if dst in primary or caps[dst] == 0:
            continue
        sources, dff = outputs[dst]
        best = [0., 0.]
        for src, sense, pair in sources:
            for incoming in ([0] if dff else [0,1]):
                prior = slews[src, incoming]
                if not np.isfinite(prior):
                    raise ValueError(f'No slew for {src}')
                for edge, (_, transition) in enumerate(pair):
                    if not dff and sense != 'non_unate' and (incoming ^ edge) != (sense == 'negative_unate'):
                        continue
                    value, _ = interpolate(transition, prior, caps[dst], counts)
                    best[edge] = max(best[edge], value)
        if min(best) <= 0:
            raise ValueError(f'No positive slew for {dst}')
        slews[dst] = best
    return slews, counts
