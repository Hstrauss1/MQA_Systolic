"""Offline consistency checks for mapped clock gates and separate routed cores."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
ASIC, STUDY, ROUTES = (ROOT / 'results' / p for p in ('asic', 'stationary', 'cluster'))
FULL = 1000 / 6
AREA = 278923.572
CONTROLS = ('cached', 'rolling2', 'paired2', 'rolling', 'direct', 'paired')
WAVES = ('stripe4', 'lean4')
SOURCES = ('baseline', 'reuse')
CORNERS = set(product(SOURCES, (15, 30, 60), (0, 10, 25)))
MAIN = ('reuse', 30, 0)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def corner(row):
    return row['source'], int(row['slew_ps']), int(row.get('load_ff') or row['incremental_wire_ff'])


def frequency(row, cap, ceiling, copies=1, extra=1., leakage=1.):
    headroom = cap / copies - float(row['leak_mw']) * leakage
    return min(ceiling, FULL * headroom / (float(row['dynamic_mw']) * extra))


class ClockedBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.power = {name: read(STUDY / f'icg_{name}_power.csv') for name in CONTROLS + WAVES}
        cls.lookup = {(name, corner(r)): r for name, rows in cls.power.items() for r in rows}

    def test_wave_equivalence(self):
        lean = read(STUDY / 'wave_lean4.csv')
        self.assertEqual(len(lean), 41)
        self.assertEqual(lean, read(STUDY / 'wave_stripe4.csv'))

    def test_map_fingerprints(self):
        for name in self.power:
            with self.subTest(design=name):
                base = 'icg_' + name
                meta = json.loads((ASIC / f'{base}_map.json').read_text())
                # A checkout can omit the large generated graphs and technology library.
                for suffix, key in (('.v', 'netlist'), ('_gates.json', 'graph_sha256')):
                    path = ASIC / (base + suffix)
                    self.assertRegex(meta[key], r'^[0-9a-f]{64}$')
                    if path.exists():
                        self.assertEqual(sha256(path.read_bytes()).hexdigest(), meta[key], path)
                for path, expected in meta['inputs'].items():
                    source = ROOT / path
                    if not source.exists() and source.suffix == '.lib':
                        continue
                    data = source.read_bytes()
                    # Accept Git line-ending conversion on tracked source inputs.
                    lf = data.replace(b'\r\n', b'\n')
                    versions=(data, lf, lf.replace(b'\n', b'\r\n'))
                    # The archived two-line ABC constraint file had an LF
                    # after the first line and a CRLF after the second.
                    if path=='experimental/rtl/map.constr' and lf.endswith(b'\n'):
                        versions+=(lf[:-1]+b'\r\n',)
                    self.assertIn(expected, {sha256(s).hexdigest() for s in versions}, path)

    def test_replay(self):
        refs = [r for r in read(STUDY / 'wave_control.csv')
                if r['source'] in SOURCES and (r['heads'], r['tokens'], r['stalls']) == ('1', '8', '0')]
        self.assertCountEqual([r['source'] for r in refs], SOURCES)
        ref = {r['source']: r for r in refs}
        cells = {(int(r['slew_ps']), int(r['incremental_wire_ff'])): r
                 for r in read(ASIC / 'gated_characterization.csv')}
        for name, rows in self.power.items():
            base = 'icg_' + name
            meta = json.loads((ASIC / f'{base}_map.json').read_text())
            counts = meta['counts']
            groups = read(STUDY / f'{base}_groups.csv')
            self.assertEqual({g['source'] for g in groups}, set(SOURCES))
            self.assertCountEqual([corner(r) for r in rows], CORNERS)
            activity = {r['source']: r for r in read(
                (STUDY if name in WAVES else ASIC) / f'{name}_activity.csv')}
            for r in rows:
                src, slew, load = corner(r)
                with self.subTest(design=name, setting=corner(r)):
                    digest = 'serial_software_sha256' if name in WAVES else 'output_sha256'
                    self.assertEqual(r['output_sha256'], ref[src][digest])
                    self.assertEqual(r['design'], base)
                    for field in ('cycles', 'output_sha256', 'reads', 'writes'):
                        k = 'ram_' + field if field in ('reads', 'writes') else field
                        self.assertEqual(r[field], activity[src][k])
                    cycles = int(r['cycles'])
                    self.assertEqual(int(r['dffs']), counts['DFF_X1'])
                    self.assertEqual(int(r['macros']), counts['fakeram45_32x64'])
                    self.assertEqual(int(r['macros']), meta['macros'])
                    gates = [g for g in groups if g['source'] == src]
                    self.assertEqual(len(gates), counts['CLKGATE_X1'])
                    self.assertEqual(len({g['clock'] for g in gates}), len(gates))
                    self.assertEqual(len(gates), int(r['logical_icgs']))
                    flops = replicas = blocked = passed = toggles = extra = 0
                    for g in gates:
                        self.assertEqual(g['design'], base)
                        width, pulses = int(g['flops']), int(g['pulses'])
                        n = (width + 23) // 24
                        self.assertEqual(n, int(g['replicas']))
                        self.assertTrue(width > 0 and 0 <= pulses <= cycles)
                        flops += width
                        replicas += n
                        blocked += width * (cycles - pulses)
                        passed += n * pulses
                        toggles += n * int(g['enable_toggles'])
                        extra += (n - 1) * int(g['enable_toggles'])
                    self.assertEqual(flops, int(r['gated_dffs']))
                    self.assertLessEqual(flops, int(r['dffs']))
                    self.assertEqual(replicas, int(r['replicated_icgs']))
                    self.assertEqual(blocked, int(r['blocked_dff_pulses']))
                    cell = {k: float(v) for k, v in cells[slew, load].items()}
                    added = replicas - len(gates) + meta['macros']
                    self.assertAlmostEqual(float(r['area_um2']), meta['area_um2'] + added * cell['area_um2'])
                    overhead = (cycles * replicas * cell['ck_fj'] + passed * cell['gck_fj']
                                + toggles * max(cell['E_rise'], cell['E_fall'])
                                + extra * 0.5 * 1.1**2 * cell['ecap_ff'])
                    self.assertAlmostEqual(float(r['icg_nj']), overhead * 1e-6)
                    f = frequency(r, 15, FULL)
                    self.assertTrue(0 < f <= FULL)
                    self.assertAlmostEqual(float(r['mhz_at_15']), f)
                    self.assertAlmostEqual(float(r['jobs_per_us']), f / cycles)
                    dyn, leak = float(r['dynamic_mw']), float(r['leak_mw'])
                    self.assertAlmostEqual(float(r['nominal_mw']), dyn + leak)
                    self.assertAlmostEqual(float(r['nominal_nj']), (dyn + leak) * cycles / FULL)
                    self.assertAlmostEqual(float(r['nj_at_15']), cycles * (dyn / FULL + leak / f))

    def test_short(self):
        rows = read(STUDY / 'clocked_short.csv')
        self.assertEqual(len(rows), 540)
        expected = product(CORNERS, WAVES, (12, 15, 18, 22, 30), (FULL, 200, 250))
        self.assertCountEqual([(corner(r), r['candidate'], int(r['cap_mw']), float(r['ceiling_mhz']))
                               for r in rows], expected)
        for r in rows:
            key = corner(r)
            cap, ceiling = float(r['cap_mw']), float(r['ceiling_mhz'])
            w = self.lookup[r['candidate'], key]
            f = frequency(w, cap, ceiling)
            self.assertAlmostEqual(float(r['candidate_mhz']), f)
            choices = {}
            for name, n in product(CONTROLS, (1, 2)):
                c = self.lookup[name, key]
                if float(c['area_um2']) * n <= AREA:
                    choices[name, n] = n * frequency(c, cap, ceiling, n) / int(c['cycles'])
            winner = r['control'], int(r['control_copies'])
            best = max(choices.values())
            self.assertAlmostEqual(choices[winner], best)
            c = self.lookup[winner[0], key]
            self.assertAlmostEqual(float(r['control_mhz']), best * int(c['cycles']) / winner[1])
            needed = best * int(w['cycles'])
            self.assertAlmostEqual(float(r['tie_mhz']), needed)
            self.assertAlmostEqual(float(r['rate']), f / needed)
            dyn = needed * float(w['dynamic_mw']) / FULL
            margin = cap - float(w['leak_mw']) - dyn
            self.assertAlmostEqual(float(r['leakage_margin_mw']), margin)
            self.assertAlmostEqual(float(r['dynamic_tolerance']), margin / dyn)

    def test_trace(self):
        rows = read(STUDY / 'clocked_trace.csv')
        self.assertEqual(len(rows), 202)
        primary = []
        for r in rows:
            key, ceiling = corner(r), float(r['ceiling_mhz'])
            extra, leakage = float(r['extra_dynamic']), float(r['extra_leakage'])
            if (int(r['b_per_6ns']), ceiling, extra, leakage) == (16, FULL, 1, 1):
                primary.append((key, r['candidate']))
            else:
                self.assertEqual(key, MAIN)
            w = self.lookup[r['candidate'], key]
            f = frequency(w, 15, ceiling, extra=extra, leakage=leakage)
            self.assertAlmostEqual(float(r['candidate_mhz']), f)
            self.assertIn(r['control'], ('cached', 'rolling2'))
            for label, field in (('control', 'rate'), ('ideal', 'rate_vs_ideal'), ('shared', 'rate_vs_shared')):
                self.assertAlmostEqual(float(r[field]), float(r[label + '_ms']) / float(r['candidate_ms']))
        self.assertCountEqual(primary, product(CORNERS, WAVES))

    def test_routed_cores(self):
        # These physical reports predate the DFF gating experiment.
        endpoints = {r['design']: r for r in read(ROUTES / 'native_endpoints.csv')}
        runs = {49894354966: ('core1050_cached', 'core1050_score4', 'core1050_stripe4'),
                49886009719: ('cached',), 49889536474: ('stripe4',)}
        for run, designs in runs.items():
            rows = read(ROUTES / f'native_{run}.csv')
            for design in designs:
                with self.subTest(design=design, run=run):
                    r, = [a for a in rows if a['design'] == design]
                    self.assertEqual((r['stage'], r['complete'], r['routed'], r['drvs']), ('power', '1', '1', '0'))
                    self.assertGreaterEqual(float(r['setup_ns']), 0)
                    self.assertGreaterEqual(float(r['hold_ns']), 0)
                    e = endpoints[design]
                    self.assertEqual(e['unexplained'], '0')
                    self.assertEqual(r['unconstrained'], e['reported_unconstrained'])
                    self.assertEqual(int(e['mask_bit_ties']), 64 * int(e['direct_clock_macros']))
                    self.assertEqual(int(r['unconstrained']), int(e['mask_bit_ties']) + int(e['output_ties']))


if __name__ == '__main__':
    unittest.main()
