"""Independently price the ICG tables and examine per-request power sensitivity."""
from collections import Counter
from functools import lru_cache
from math import ceil, isclose
import clocked_budget as cb


def check(row, **metrics):
    for col, expected in metrics.items():
        saved = row[col]
        match = (saved == expected if isinstance(expected, str) else
                 isclose(float(saved), expected, rel_tol=1e-10, abs_tol=1e-10))
        assert match, (col, saved, expected, row)


def clocks(r, cap=15, copies=1, ceiling=cb.FULL, dynamic=1, leakage=1):
    """Budget each copy separately, starting from milliwatts per MHz."""
    available = cap / copies - leakage * float(r['leak_mw'])
    assert available > 0 and copies * float(r['area_um2']) <= cb.AREA
    return min(ceiling, available / (float(r['dynamic_mw']) * .006 * dynamic))


def controls(data, cap, ceiling):
    for name in cb.CONTROLS:
        r = data[name]
        for copies in (1, 2):
            if copies * float(r['area_um2']) <= cb.AREA and copies * float(r['leak_mw']) < cap:
                yield name, copies, clocks(r, cap, copies, ceiling)


def prefix(n, stride):
    """Total causal prefix lengths n, n-stride, ... down to the last positive term."""
    if n <= 0:
        return 0
    count = ceil(n / stride)
    return count * (n + (n - 1) % stride + 1) // 2


def wave(n, kv=32, q=32, out=33):
    padded = n + n % 2
    groups = ceil(padded / 8)
    pages = groups * (groups + 1) // 2
    initial = padded - 8 * (groups - 1)
    # Each page's final 32-clock launch has a 184-clock drain in its place.
    compute = 32 * prefix(padded, 2) + 152 * pages + 64 * (groups - (initial == 2))
    def launch_delay(rows):
        return q + 32 * ceil((rows - 1) * (q - 32) / 32)
    compute += launch_delay(initial) + (groups - 1) * launch_delay(8)
    return compute + out * padded + kv * prefix(padded, 8)


def two(n, rolling, kv=32, q=32, out=33):
    tiles = ceil(n / 2)
    cycles = 115 * prefix(n, 2) + (1 if rolling else tiles)
    cycles += n * (q + out) + min(n, 8) * kv
    cycles += prefix(n - 8, 2) * max(kv - 115, 0)
    cycles += max(tiles - 5, 0) * max(2 * kv - 805, 0)
    if rolling:
        cycles -= min(114, out) + (n // 2 - 1) * min(114, q + out)
    return cycles


def shared(n, cost):
    keys = min(8, n) + prefix(n - 8, 4)
    return max(115 * prefix(n, 4), 32 * keys, ceil((512 * keys + 776 * n) * cost - 1e-10))


def audit(corners, hist):
    """Recalculate the saved aggregates without calling the production schedule or power solver."""
    short = cb.read(cb.OUT / 'clocked_short.csv')
    trace = cb.read(cb.OUT / 'clocked_trace.csv')
    assert len(short) == 540 and len(trace) == 202 and min(hist) >= 2
    useful = sum(prefix(n, 1) * k for n, k in hist.items())

    @lru_cache(None)
    def cycles(kind, kv, q, out):
        return sum(k * (wave(n, kv, q, out) if kind == 'wave' else
                        two(n, kind == 'rolling2', kv, q, out)) for n, k in hist.items())

    def elapsed(kind, copies, freq, bus):
        cost = .006 * copies * freq / bus
        beats = [max(native, ceil(size * cost - 1e-10))
                 for size, native in ((512, 32), (256, 32), (520, 33))]
        return cycles(kind, *beats) / (1000 * freq * copies)

    covered = set()
    for row in short + trace:
        key = row['source'], int(row['slew_ps']), int(row['load_ff'])
        data = corners[key]
        cap, ceiling = int(row.get('cap_mw', 15)), float(row['ceiling_mhz'])
        opts = list(controls(data, cap, ceiling))
        candidate = data[row['candidate']]
        if 'cap_mw' in row:
            def jobs(opt):
                name, copies, f = opt
                return copies * f / int(data[name]['cycles'])
            best = max(opts, key=jobs)
            f = clocks(candidate, cap, ceiling=ceiling)
            check(row, control=best[0], control_copies=best[1], control_mhz=best[2],
                  candidate_mhz=f, rate=f / (int(candidate['cycles']) * jobs(best)))
            continue
        bus = int(row['b_per_6ns'])
        dynamic, leakage = float(row['extra_dynamic']), float(row['extra_leakage'])
        covered.add((key, row['candidate'], bus, ceiling, dynamic, leakage))
        f = clocks(candidate, ceiling=ceiling, dynamic=dynamic, leakage=leakage)
        ms = elapsed('wave', 1, f, bus)
        refs = [(elapsed(d, c, hz, bus), d, c) for d, c, hz in opts if d in ('cached', 'rolling2')]
        ref, name, copies = min(refs, key=lambda x: x[0])
        def lanes(opt):
            return opt[1] * (4 if opt[0] in cb.FOUR else 2)
        ideal = max(opts, key=lambda opt: lanes(opt) * opt[2])
        four = max((opt for opt in opts if lanes(opt) == 4), key=lambda opt: opt[2])
        ideal_ms = 115 * useful / (1000 * lanes(ideal) * ideal[2])
        shared_ms = sum(k * shared(n, .006 * four[2] / bus) for n, k in hist.items()) / (1000 * four[2])
        check(row, candidate_mhz=f, candidate_ms=ms, control=name, copies=copies, control_ms=ref,
              rate=ref / ms, ideal_matched_control=ideal[0], ideal_copies=ideal[1], ideal_ms=ideal_ms,
              rate_vs_ideal=ideal_ms / ms, shared_control=four[0], shared_copies=four[1],
              shared_ms=shared_ms, rate_vs_shared=shared_ms / ms)
    assert len(covered) == len(trace)
    assert all((key, name, 16, cb.FULL, 1, 1) in covered for key in corners for name in cb.CANDIDATES)


def coverage(corners, hist):
    for key, data in sorted(corners.items()):
        for name, r in data.items():
            check(r, mhz_at_15=clocks(r))
        # Verify the winning four-column design independently for every setting.
        opts = list(controls(data, 15, cb.FULL))
        assert max(opts, key=lambda x: x[1] * x[2] * (2 if x[0] in cb.FOUR else 1))[0] == 'rolling'
        a, b, c = (clocks(data[d]) for d in ('lean4', 'rolling', 'rolling2'))
        assert c == cb.FULL and b < cb.FULL and a < cb.FULL
        points = []
        for n, count in sorted(hist.items()):
            points.append((n, count, wave(n) / a, two(n, True) / c,
                           shared(n, .006 * b / 16) / b, 115 * prefix(n, 1) / (4 * b)))
        # At this link all single engines use native beats. Scaling dynamic
        # energy up slows power-limited engines in direct proportion.
        for factor in (1, 1.1, 1.2, 1.23, 1.25, 1.4):
            for upper in (0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384):
                lower = 1 if upper <= 8 else upper // 2 + 1
                subset = [p for p in points if not upper or lower <= p[0] <= upper]
                short = sum(k * t for n, k, t, *_ in subset if n <= 8)
                long = sum(k * t for n, k, t, *_ in subset if n > 8)
                total = short + long * factor
                row = dict(source=key[0], slew_ps=key[1], load_ff=key[2],
                           lean4_dynamic_over8=factor, min_length=lower,
                           max_length=upper or 'all', requests=sum(p[1] for p in subset),
                           lean4_us=total)
                for idx, label in enumerate(('rolling2', 'shared', 'ideal'), start=3):
                    ref = sum(p[1] * p[idx] for p in subset)
                    losses = [p for p in subset if p[2] * (factor if p[0] > 8 else 1) >= p[idx]]
                    row[label + '_us'] = ref
                    row[label + '_wins_for_lean4'] = row['requests'] - sum(p[1] for p in losses)
                    row[label + '_largest_nonwin'] = max((p[0] for p in losses), default='')
                    row[label + '_ratio'] = ref / total
                    row[label + '_tie_factor'] = (ref - short) / long if long else ''
                yield row


if __name__ == '__main__':
    corners = cb.load()
    hist = Counter(n for _, _, n in cb.requests())
    assert len(hist) == 4119 and sum(hist.values()) == 28185
    audit(corners, hist)
    rows = list(coverage(corners, hist))
    cb.save('lengths', rows)
    base = [r for r in rows if r['max_length'] == 'all' and r['lean4_dynamic_over8'] == 1]
    for label in ('rolling2', 'shared', 'ideal'):
        for suffix in ('_wins_for_lean4', '_tie_factor', '_largest_nonwin'):
            values = [r[label + suffix] for r in base]
            print(label + suffix, min(values), max(values))
    print('Checked 540 short points, 202 trace points,', len(rows), 'coverage rows')
