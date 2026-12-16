"""Audit long PE streams with a stable FP64 reference and a separate FP32 model.

The primary reference uses weighted prefix sums, without an online max update
or an attention matrix. The second model mirrors lane order and fixed-point
exponential rounding, so bit equality is a separate question from accuracy.
"""
import argparse
import csv
import math
import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

from check_long_sim import CASES, OUT, fixture_hash, rtl_hash, stream

EXTENDED = ('normal', 'rising_max', 'tiny_tail')
ATOL = 5e-6
RTOL = 1e-5


def dense(scores, v, prefixes=False):
    """Shift all logits by one common maximum. Check that no weight underflows."""
    scores = np.asarray(scores, dtype='f8')
    weights = np.exp(scores - scores.max())
    if np.any(weights == 0):
        raise ValueError('Reference needs blockwise rescaling for this fixture')
    values = v.astype('f8')
    final = weights @ values / math.fsum(weights)
    if not prefixes:
        return final
    # One positive common scale cancels for every prefix. Each column is
    # independent. Keep only T*d storage and work, even for long inputs.
    values *= weights[:, None]
    np.cumsum(values, axis=0, out=values)
    values /= np.cumsum(weights)[:, None]
    np.testing.assert_allclose(values[-1], final, rtol=1e-11, atol=1e-13)
    values[-1] = final
    return values


def fixed_exp(delta):
    """Independent reconstruction of the finite nonpositive LUT path."""
    # Recompute coefficients by formula without reading Verilog constants.
    h = math.log(2) / 128
    table = np.array([[round(2**(28-j/128) * c) for c in (1., h, h*h/2)]
                      for j in range(128)], dtype='i8')
    mag = np.abs(delta).view('u4').astype('i8')
    e = mag >> 23
    mantissa = (mag & 0x7fffff) | 0x800000
    log2e = round(2**31 / math.log(2))
    raw = (mantissa * log2e) >> np.clip(153 - e, 20, 54)
    whole = raw >> 28
    a, b, c = table[(raw >> 21) & 127].T
    t = raw & ((1 << 21)-1)
    linear = b - ((c*t + (1 << 20)) >> 21)
    val = a - ((t*linear + (1 << 20)) >> 21)
    significand = (val+8) >> 4
    # Adding the hidden bit automatically handles an exponent carry.
    packed = ((125-whole) << 23) + significand
    packed[(e >= 134) | (whole >= 126)] = 0
    packed[e < 99] = 0x3f800000
    return packed.astype('u4').view('f4')


def recurrence(v, replaces, factors, dtype):
    """One multiply then one add per side, with no fused contraction.

    FP16 operands in these fixtures produce normal or zero FP32 products.
    The only extreme softmax difference is deliberately flushed to zero
    in the exponential before its multiplication.
    """
    n, d = v.shape
    updates = np.ones((n, d+1), dtype=dtype)
    updates[:, 1:] = v
    alpha = np.where(replaces, factors, np.float32(1)).astype(dtype)
    beta = np.where(replaces, np.float32(1), factors).astype(dtype)
    updates *= beta[:, None]
    # The first contribution has unit weight and no old state.
    updates[0] += dtype(0)
    for i in range(1, n):
        updates[i] += updates[i-1] * alpha[i]
    return updates


def block_merge(scores, v, size=32):
    """Software experiment. Form local FP32 states then merge in key order.

    Vectorize across blocks only. Mask the padded last keys by duplicating
    the last score (no max change) and setting the new contribution to zero.
    Every score and factor uses the original precision and LUT.
    """
    n, d = v.shape
    pad = -n % size
    s = np.pad(scores, (0, pad), mode='edge').reshape(-1, size)
    high = np.maximum.accumulate(s, axis=1)
    prev = np.column_stack([s[:, 0], high[:, :-1]])
    f = fixed_exp((np.minimum(s, prev)-high).ravel()).reshape(s.shape)
    a = np.where(s > prev, f, np.float32(1))
    b = np.where(s > prev, np.float32(1), f)
    local = np.zeros((n+pad, d+1), dtype='f4')
    local[:n, 0] = 1
    local[:n, 1:] = v
    local = local.reshape(-1, size, d+1)
    local *= b[:, :, None]
    for j in range(1, size):
        local[:, j] += a[:, j, None] * local[:, j-1]
    # The block denominator and numerators share one merge scale.
    m = high[:, -1]
    running = np.maximum.accumulate(m)
    previous = np.concatenate([m[:1], running[:-1]])
    factors = fixed_exp(np.minimum(m, previous)-running)
    alpha = np.where(m > previous, factors, np.float32(1))
    beta = np.where(m > previous, np.float32(1), factors)
    blocks = local[:, -1] * beta[:, None]
    for i in range(1, len(m)):
        blocks[i] += alpha[i] * blocks[i-1]
    return blocks[-1, 1:].astype('f8') / float(blocks[-1, 0])


def software(q, k, v, width):
    n = len(k)
    products = (k.astype('f4') * q.astype('f4')).reshape(n, 128//width, width)
    partial = np.cumsum(products, axis=1, dtype='f4')[:, -1, :]
    sums = np.cumsum(partial, axis=1, dtype='f4')[:, -1] + np.float32(0)
    scores = sums * np.float32(1/math.sqrt(128))
    high = np.maximum.accumulate(scores)
    prev = np.concatenate([scores[:1], high[:-1]])
    replaces = scores > prev
    delta = np.minimum(scores, prev) - high
    factors = fixed_exp(delta)
    normal = recurrence(v, replaces, factors, np.float32)
    model = np.column_stack([scores, high, normal])
    # Two controlled substitutions, holding scores and comparison order fixed.
    wide = recurrence(v, replaces, factors, np.float64)[-1]
    nearest = np.exp(delta.astype('f8')).astype('f4')
    nearest[nearest < np.finfo('f4').tiny] = 0
    ideal = recurrence(v, replaces, nearest, np.float32)[-1].astype('f8')
    return model, wide[1:]/wide[0], ideal[1:]/ideal[0], int(np.sum(factors != nearest))


def maxabs(x):
    return float(np.max(np.abs(x)))


def audit(name, n, stalls, rtl):
    q, k, v = stream(name, n)
    scores = k.astype('f8') @ q.astype('f8') / math.sqrt(128)
    golden = dense(scores, v, prefixes=True)
    denom = math.fsum(np.exp(scores - scores.max()))
    records, checkpoints, outputs = [], [], []
    for mode in ('c4','c8'):
        pred, wide, ideal, exp_diff = software(q, k, v, int(mode[1:]))
        mismatches = ''
        if rtl:
            with np.load(OUT / f'{mode}_{name}.npz', allow_pickle=False) as data:
                if str(data['rtl_sha256']) != rtl_hash():
                    raise RuntimeError(f'{mode} {name}: RTL source changed, regenerate traces')
                if str(data['fixture_sha256']) != fixture_hash(q, k, v, stalls):
                    raise RuntimeError(f'{mode} {name}: fixture changed, regenerate traces')
                current = data['words'].view('f4')
            if current.shape != (n,131):
                raise ValueError(f'Expected {n} prefix states of 131 words each')
            different = current.view('u4') != pred.view('u4')
            mismatches = int(different.sum())
            if mismatches:
                pos = np.unravel_index(np.argmax(different), different.shape)
                print(f"First mismatch at prefix {pos[0]+1}, word {pos[1]} "
                      f"RTL {current.view('u4')[pos]:08x} model {pred.view('u4')[pos]:08x}")
        else:
            current = pred
        normalized = current[:,3:].astype('f8') / current[:,2:3].astype('f8')
        errors = np.abs(normalized - golden)
        exceeded = errors > ATOL + RTOL*np.abs(golden)
        bad = np.flatnonzero(np.any(exceeded,axis=1))
        dot_only = dense(current[:,0], v)
        blocked = block_merge(current[:,0], v)
        row = dict(source='rtl' if rtl else 'software', design=mode, case=name, tokens=n,
                   stalls=stalls, word_mismatches=mismatches,
                   final_max_abs=maxabs(errors[-1]), final_rmse=float(np.sqrt(np.mean(errors[-1]**2))),
                   final_failed_lanes=int(exceeded[-1].sum()), worst_prefix_max_abs=maxabs(errors),
                   first_failed_prefix=int(bad[0]+1) if len(bad) else '',
                   failed_prefixes=len(bad), score_max_abs_error=maxabs(current[:,0]-scores),
                   denom_fp64=denom, denom_final=float(current[-1,2]),
                   lane0_fp64=float(golden[-1,0]), lane0_final=float(normalized[-1,0]),
                   dot_only_final_max_abs=maxabs(dot_only-golden[-1]),
                   wide_state_final_max_abs=maxabs(wide-golden[-1]),
                   nearest_exp_final_max_abs=maxabs(ideal-golden[-1]),
                   sw_block32_final_max_abs=maxabs(blocked-golden[-1]),
                   sw_block32_failed_lanes=int((np.abs(blocked-golden[-1]) >
                                                 ATOL+RTOL*np.abs(golden[-1])).sum()),
                   exp_diff_count=exp_diff)
        records.append(row)
        print(f"{row['source']:8} {mode} {name:16s} {n:5d} final={row['final_max_abs']:.6g} "
              f"worst={row['worst_prefix_max_abs']:.6g} failed={len(bad)} "
              f"word_mismatches={mismatches if rtl else 'n/a'}",
              flush=True)
        for prefix in sorted({1, 64, 512, n//2, n-1, n, *[2**i for i in range(10,16)]}):
            if prefix <= n:
                checkpoints.append(dict(source=row['source'], design=mode, case=name, tokens=n,
                                        prefix=prefix, max_abs=maxabs(errors[prefix-1]),
                                        failed_lanes=int(exceeded[prefix-1].sum())))
        for lane in range(128):
            outputs.append(dict(source=row['source'], design=mode, case=name, tokens=n,
                                lane=lane, reference=golden[-1,lane], normalized=normalized[-1,lane]))
    return records, checkpoints, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--software-only', action='store_true', help='Skip Icarus trace validation')
    group.add_argument('--available', action='store_true', help='Analyze completed RTL pairs')
    group.add_argument('--rtl-cases', nargs='+', choices=list(CASES),
                       help='Require RTL for these cases and use the software model for others')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # Two limiting cases reproduce the serial order. Test both, including
    # an incomplete last block, before reporting the regrouped estimates.
    for fixture in CASES:
        q, k, v = stream(fixture, 131)
        for width in (4, 8):
            raw = software(q, k, v, width)[0]
            final = raw[-1, 3:].astype('f8') / float(raw[-1, 2])
            for size in (1, len(k), len(k)+5):
                np.testing.assert_array_equal(block_merge(raw[:, 0], v, size), final)
    tables = {'summary':[], 'checkpoints':[], 'outputs':[]}
    jobs = []
    for key, (n, stalls) in CASES.items():
        use_rtl = not args.software_only
        if args.available:
            use_rtl = all((OUT/f'{mode}_{key}.npz').is_file() for mode in ('c4','c8'))
        if args.rtl_cases:
            use_rtl = key in args.rtl_cases
        jobs.append((key,n,stalls if use_rtl else 0,use_rtl))
    jobs += [(key,32768,0,False) for key in EXTENDED]
    for job in jobs:
        for dst, rows in zip(tables.values(), audit(*job)):
            dst.extend(rows)
    prefix = 'partial_' if args.available or args.software_only else ''
    for name, table in tables.items():
        with (OUT / f'{prefix}{name}.csv').open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    mismatches = sum(r['word_mismatches'] for r in tables['summary'] if r['source']=='rtl')
    if mismatches:
        raise AssertionError(f'{mismatches} words differ from the FP32 software model')
    print('Accuracy threshold failures are reported in the CSV, never discarded.')


if __name__ == '__main__':
    main()
