"""Settled-transition switching and static leakage model for a mapped attention PE."""
import argparse
import csv
import gzip
from collections import Counter
import re
from graphlib import TopologicalSorter
from pathlib import Path

import numpy as np

from liberty_paths import analyze, attr, groups, read_top


ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'results/pe/cells.lib'
OUT = ROOT / 'results/power'


def read_power_lib():
    text = re.sub(r'/\*.*?\*/', '', LIB.read_text(encoding='utf8'), flags=re.S)
    if attr(text, 'leakage_power_unit') != '1nW' or 'capacitive_load_unit(1,ff)' not in ''.join(text.split()):
        raise ValueError('Expected Nangate capacitances in fF and leakage in nW')
    cells = {}
    for name, body in groups(text, 'cell'):
        inputs, outputs = {}, {}
        for pin, block in groups(body, 'pin'):
            if attr(block, 'direction') == 'input':
                inputs[pin] = float(attr(block, 'capacitance', '0'))
            else:
                outputs[pin] = attr(block, 'function')
        cells[name] = (float(attr(body, 'cell_leakage_power', 'nan')), inputs, outputs)
    return float(attr(text, 'nom_voltage')), cells


def gate_expression(function, pins):
    # Parse only the library's bitwise gate subset. The generated code contains
    # fixed operators, parentheses and validated integer net indices exclusively.
    if not function or not re.fullmatch(r'[A-Z0-9&|!^() ]+', function):
        raise ValueError(f'Unsupported gate {function}')

    def signal(match):
        bit = pins[match.group()]
        if type(bit) is not int or bit < 0:
            raise ValueError('Expected a scalar net')
        return f'n[{bit}]'

    return re.sub(r'[A-Z0-9]+', signal, function).replace('!', '~')


class GatePE:
    """Evaluate all combinational logic once before each synchronous edge."""

    def __init__(self, netlist, library):
        name, top = read_top(netlist)
        if name not in ('attention_pe','linked_pe'):
            raise ValueError(f'Expected attention_pe or linked_pe, found {name}')
        self.linked = name=='linked_pe'
        self.ports = {p:spec['bits'] for p,spec in top['ports'].items()}
        self.inputs = {b for spec in top['ports'].values() if spec['direction']=='input'
                       for b in spec['bits']}
        self.outputs = [b for spec in top['ports'].values() if spec['direction']=='output'
                        for b in spec['bits']]
        self.clk, = self.ports['clk']
        self.qw = len(self.ports['q_in' if self.linked else 'q']) // 16
        self.vw = len(self.ports['v']) // 16
        graph, assignments = TopologicalSorter(), {}
        flops, caps = [], {}
        self.leak_nw = 0.0
        self.cells = 0
        for c in top['cells'].values():
            kind = c['type']
            if kind == '$scopeinfo':
                continue
            leak, ins, outs = library[kind]
            self.cells += 1
            self.leak_nw += leak
            pins = {p:bits[0] for p,bits in c['connections'].items() if bits}
            if any(type(b) is not int or b < 0 for b in pins.values()):
                raise ValueError(f'Expected integer scalar net in {kind}')
            for p,cap in ins.items():
                bit = pins[p]
                caps[bit] = caps.get(bit, 0.0) + cap
            if kind in ('DFF_X1', 'DFF_X2'):
                if pins['CK'] != self.clk:
                    raise ValueError('Expected one direct clock')
                for pin in ('Q', 'QN'):
                    if pin in pins:
                        flops.append((pins[pin], pins['D'], pin == 'QN'))
                continue
            for pin, function in outs.items():
                if pin not in pins:
                    continue
                bit = pins[pin]
                graph.add(bit, *(pins[p] for p in ins))
                assignments[bit] = f' n[{bit}] = ({gate_expression(function, pins)}) & 1'
        if not np.isfinite(self.leak_nw):
            raise ValueError('Missing cell leakage')
        self.dst, self.src, self.inv = np.array(flops, dtype=np.intp).T
        driven = self.inputs | set(assignments) | set(self.dst)
        self.driven = sorted(driven)
        if (set(caps) | set(self.outputs)) - driven:
            raise ValueError('Undriven nets')
        # Compile the topologically sorted schedule once to avoid interpreting
        # arbitrary Boolean text or doing graph traversals on every clock.
        schedule = [assignments[b] for b in graph.static_order() if b in assignments]
        self.blocks = []
        for i in range(0, len(schedule), 4096):
            env = {'__builtins__': {}}
            exec('def settle(n):\n' + '\n'.join(schedule[i:i+4096]), env)
            self.blocks.append(env['settle'])
        length = max(driven)+1
        self.cap = np.zeros(length)
        for bit, value in caps.items():
            self.cap[bit] = value
        self.s = bytearray(length)
        self.a = np.frombuffer(self.s, dtype=np.uint8)
        self.previous = self.a.copy()
        self.rises = np.zeros(length, dtype=np.int64)
        self.toggles = self.rises.copy()
        self.cycles = 0

    def get(self, name):
        return sum(self.s[b] << i for i,b in enumerate(self.ports[name]))

    def tick(self, measure=True, **signals):
        for port, word in signals.items():
            value = int(word)
            for b in self.ports[port]:
                self.s[b] = value & 1
                value >>= 1
            if value:
                raise ValueError(f'Word too wide on {port}')
        for block in self.blocks:
            block(self.s)
        if measure:
            change = self.a ^ self.previous
            self.rises += change & self.a
            self.toggles += change
            self.cycles += 1
        self.previous[:] = self.a
        # Sample visible outputs before clocking the DFFs. The data nets
        # exclude the global clock, whose activity is added analytically.
        result = {p:self.get(p) for p in ('start_ready','qk_ready','uv_ready','u_valid','done_valid')}
        if result['u_valid']:
            result['u_out'] = self.get('u_out')
        if result['done_valid']:
            for p in (('m_out', 'l_out', 'live_out', 'remaining_out') if self.linked
                      else ('m_out', 'l_out', 'score')):
                result[p] = self.get(p)
        self.a[self.dst] = self.a[self.src] ^ self.inv
        return result


def wide(bits, i, w, per):
    return sum(int(x) << (per*j) for j,x in enumerate(bits[i:i+w]))


def exercise(pe, keys, seed):
    """Drive an unstalled query and check every prefix against dense FP64."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=128).astype('f2')
    k, v = rng.normal(size=(2, keys, 128)).astype('f2')
    scores = k.astype('f8') @ q.astype('f8') / np.sqrt(128.)
    high = np.maximum.accumulate(scores)
    weights = np.exp(np.where(np.tri(keys, dtype=bool), scores[None,:]-high[:,None], -np.inf))
    reference = np.column_stack((scores,high,weights.sum(1),weights @ v.astype('f8')))
    state = np.zeros(131, dtype=np.uint32)
    results, ticks = [], []
    for _ in range(3):
        pe.tick(False, reset=1, u_ready=1, done_ready=1)
    for j in range(keys):
        start = pe.cycles
        row = pe.tick(reset=0, start_valid=1, first=j==0, m_in=state[1], l_in=state[2])
        assert row['start_ready']
        for i in range(0,128,pe.qw):
            row = pe.tick(start_valid=0, qk_valid=1,
                          q=wide(q.view('u2'),i,pe.qw,16), k=wide(k[j].view('u2'),i,pe.qw,16))
            assert row['qk_ready']
        i, numer = 0, []
        while pe.cycles-start < 600:
            signals = {}
            if i < 128:
                signals = dict(v=wide(v[j].view('u2'),i,pe.vw,16),
                               u_in=wide(state[3:],i,pe.vw,32))
            row = pe.tick(qk_valid=0, uv_valid=i<128, **signals)
            if row['uv_ready'] and i < 128:
                i += pe.vw
            if row['u_valid']:
                numer.extend((row['u_out'] >> (32*z)) & 0xffffffff for z in range(pe.vw))
            if row['done_valid']:
                break
        assert row['done_valid'] and i==len(numer)==128
        state[:] = [row['score'], row['m_out'], row['l_out'], *numer]
        results.append(state.copy())
        ticks.append(pe.cycles-start)
    assert len(set(ticks)) == 1
    actual = np.array(results).view('f4').astype('f8')
    np.testing.assert_allclose(actual, reference, atol=3e-5, rtol=2e-5)
    return float(abs(actual-reference).max())


def estimate(name, data, model, keys, voltage, period, error, load=5.0):
    """Each charging edge costs C V². 1 fF × 1 V² is 1 fJ."""
    internal = model.cap.copy()
    internal[list(model.inputs)] = 0
    unit = voltage**2 / (1000 * keys)
    charging = model.rises
    clock = model.cap[model.clk]*model.cycles*unit
    gates = float((internal * charging).sum())*unit
    external = float(((model.cap-internal)*charging).sum())*unit
    out = int(charging[model.outputs].sum())*load*unit
    leak = model.leak_nw * period * model.cycles / keys * 1e-6
    data.append(dict(design=name, qk_width=model.qw, uv_width=model.vw, keys=keys,
                     cells=model.cells, period_ns=period, cycles_per_key=model.cycles//keys,
                     voltage=voltage, output_load_ff=load, clock_pin_ff=model.cap[model.clk],
                     nonclock_toggles=int(model.toggles.sum()), nonclock_rises=int(charging.sum()),
                     leakage_uw=model.leak_nw/1000, net_pj=gates, input_pj=external,
                     output_pj=out, clock_pin_pj=clock, leakage_pj=leak,
                     subtotal_pj_per_key=gates+external+out+clock+leak, max_abs_error=error))


def run(names, keys, seed, append=False):
    if keys < 1:
        raise ValueError('Expected at least one key')
    voltage, library = read_power_lib()
    data = []
    OUT.mkdir(parents=True,exist_ok=True)
    for name in names:
        if not re.fullmatch(r'(?:pipe|direct|[wbc](?:1|2|4|8|16|32|64|128))', name):
            raise ValueError(f'Unknown PE design {name}')
        src = ROOT / 'results' / ('pe' if name in ('pipe','direct') else 'width')
        path = src / f'{name}_buffered.json'
        model = GatePE(path, library)
        if name[0] in 'wbc':
            width = int(name[1:])
            assert model.vw == width and model.qw == (1 if name[0]=='w' else width)
        timing = analyze(LIB, path)
        assert timing['cells'] == model.cells
        period = timing['paths']['register_to_register']['delay_ns']
        error = exercise(model, keys, seed)
        estimate(name,data,model,keys,voltage,period,error)
        data[-1]['seed'] = seed
        print(data[-1], flush=True)
        with gzip.open(OUT / f'{name}_activity.csv.gz', 'wt', newline='') as f:
            w = csv.writer(f)
            w.writerow(('bit','source','pin_ff','output_pins','toggles','rises'))
            outputs = Counter(model.outputs)
            for b in model.driven:
                cap = model.cap[b]
                clk = b == model.clk
                w.writerow((b, 'clock' if clk else 'input' if b in model.inputs else 'cell',
                            cap,outputs[b], 2*model.cycles if clk else model.toggles[b],
                            model.cycles if clk else model.rises[b]))
    if append:
        with (OUT / 'estimates.csv').open(newline='') as f:
            data = [d for d in csv.DictReader(f) if d['design'] not in names] + data
    with (OUT / 'estimates.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('designs', nargs='*', default=['pipe','direct'])
    cli.add_argument('--keys', type=int, default=6)
    cli.add_argument('--seed', type=int, default=2323)
    cli.add_argument('--append', action='store_true', help='Keep estimates for other designs')
    args = cli.parse_args()
    run(args.designs,args.keys,args.seed,args.append)
