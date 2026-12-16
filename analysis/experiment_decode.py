"""Run a cold single-query decode experiment. Only standard library required.

The array comparison changes direction and feedback cost. The second comparison
holds the number of dot accumulators, upper lanes, exp units and KV slots fixed
while splitting a compact stream into independent states. See experimental/README.md.
"""
import csv
import json
from math import ceil
from pathlib import Path

from decode_events import simulate_decode

OUT = Path(__file__).resolve().parents[1] / 'results' / 'decode'
HEADS, D = 64, 128


def striped_stream(tokens, stripes, bandwidth, return_bw, *, slots=128, exp_issue=4,
                   overlap_exp=False, max_stages=0):
    """Deterministic, round-robin KV dispatch to independent FP32 states.

    Each head receives 32 serial dot MACs, 128 total vector lanes split equally,
    one pair of exp units (latency 4), and the shared KV ring. Each token's dot
    takes 128 cycles. Time the first head; 63 cycles later the last head finishes.
    Throttle arrivals to avoid needing a score queue. No inter-stripe messages
    until a serialized reduction into stripe 0 using only its vector lanes.
    In overlap_exp mode the max recurrence has a one-cycle bypass. Computing
    rescaling factors for a later token may overlap an earlier vector update.
    max_stages=0 folds max into exp issue. Positive L inserts a pipelined
    L-cycle comparator before exp, with feedback to the same stripe after L.
    """
    if not (1 <= stripes <= min(32, tokens) and 32 % stripes == 0):
        raise ValueError('stripes must divide 32 and each must have a key')
    if min(bandwidth, return_bw, slots, exp_issue) <= 0 or exp_issue > 4:
        raise ValueError('bandwidths, slots and exp interval must be positive')
    if type(max_stages) is not int or max_stages < 0:
        raise ValueError('max_stages must be a nonnegative integer')
    width = 128 // stripes
    transfer = ceil(4 * D / bandwidth)
    vector = ceil(3 * D / width)
    bus_free = ceil(HEADS * D * 2 / bandwidth)
    skew = HEADS - 1
    slot_free = [0] * slots
    mac_free = [0] * 32
    state_free = [0] * stripes
    max_free = [0] * stripes
    exp_free = 0
    for j in range(tokens):
        unit, group, slot = j % 32, j % stripes, j % slots
        # Reserve data movement, dot-product unit and future exp issue together.
        # In bypass mode the vector accumulator must be free when the
        # factors arrive four cycles *after* exp issue.
        earliest = max(max_free[group], exp_free - max_stages,
                       state_free[group] - (4 + max_stages if overlap_exp else 0))
        start = max(bus_free, slot_free[slot], mac_free[unit] - transfer,
                    earliest - D - transfer)
        bus_free = start + transfer
        score = bus_free + D
        issue = score + max_stages
        assert bus_free >= mac_free[unit] and score >= max_free[group]
        assert issue >= exp_free and issue + 4 >= state_free[group]
        assert overlap_exp or score >= state_free[group]
        mac_free[unit] = score
        max_free[group] = issue
        exp_free = issue + exp_issue
        state_free[group] = issue + 4 + vector
        slot_free[slot] = state_free[group] + skew
    scan = max(state_free) + skew
    message = HEADS * (D + 2) * 4
    merge = (stripes-1) * (ceil(message/return_bw) + 8 + ceil(6*D/width))
    total = scan + merge + ceil(HEADS*D*2 / bandwidth)
    return dict(T=tokens, bandwidth=bandwidth, return_bw=return_bw, stripes=stripes,
                slots=slots, exp_issue=exp_issue, overlap_exp=overlap_exp, max_stages=max_stages,
                cycles=total, reduction_cycles=merge,
                lower_macs=32*HEADS, upper_lanes=128*HEADS, exp_pairs=HEADS,
                state_bytes=message*stripes, reserved_state_bytes=message*32,
                kv_storage_bytes=slots*4*D, dram_bytes=(tokens+HEADS)*4*D)


def comparison():
    """Time the actual event queues at each point. Hold one query per head."""
    for t in (2048, 8192, 8193, 32768):
        for bw in (32, 128, 512):
            stream = simulate_decode(t, mode='stream', bandwidth=bw)
            for c in (16, 64, 256, 1024, 2048):
                for overlap in (False, True):
                    args = dict(T=t, columns=c, bandwidth=bw, overlap_refill=overlap)
                    alt = simulate_decode(mode='alternating', **args)
                    for link in (64, 512):
                        fb = simulate_decode(mode='feedback', feedback_bandwidth=link, **args)
                        assert stream['dram_bytes'] == alt['dram_bytes'] == fb['dram_bytes']
                        assert alt['cycles'] + fb['feedback_cycles'] == fb['cycles']
                        assert alt['score_count'] == HEADS*t
                        yield dict(T=t, columns=c, bandwidth=bw, return_bw=link,
                                   refill_overlap=overlap, passes=alt['passes'],
                                   feedback=fb['cycles'], alternating=alt['cycles'],
                                   stream=stream['cycles'], saved=fb['feedback_cycles'],
                                   max_clock_loss_pct=round(100*fb['feedback_cycles']/fb['cycles'],5),
                                   dram_bytes=fb['dram_bytes'], array_macs=fb['lower_macs'],
                                   stream_macs=stream['lower_macs'], array_upper=fb['upper_lanes'],
                                   stream_upper=stream['upper_lanes'])


def partitions():
    for t in (65, 2048, 8192, 8193, 32768, 131072):
        for bw in (32, 128, 512):
            for link in (64, 512):
                for issue in (1, 4):
                    ref = simulate_decode(t, mode='stream', bandwidth=bw)
                    for bypass in (False, True):
                        for stripes in (1, 2, 4, 8, 16, 32):
                            r = striped_stream(t, stripes, bw, link, exp_issue=issue,
                                               overlap_exp=bypass)
                            assert r['dram_bytes'] == ref['dram_bytes']
                            if stripes == 1:
                                base = r['cycles']
                                if not bypass:
                                    assert base == ref['cycles']
                            r['speedup_vs_one'] = round(base/r['cycles'],5)
                            r['speedup_vs_serial'] = round(ref['cycles']/r['cycles'],5)
                            yield r


def max_sensitivity():
    """Is the one-state result robust to longer maximum feedback paths?"""
    for bw in (32, 128, 512):
        for link in (64, 512):
            for stages in range(9):
                for stripes in (1, 2, 4, 8, 16, 32):
                    r = striped_stream(8192, stripes, bw, link, overlap_exp=True,
                                       max_stages=stages)
                    if stripes == 1:
                        base = r['cycles']
                    r['speedup_vs_one'] = round(base/r['cycles'], 5)
                    yield r


def write(name, data):
    rows = list(data)
    with (OUT/name).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write('arrays.csv', comparison())
    write('stripes.csv', partitions())
    write('max_sensitivity.csv', max_sensitivity())
    for mode in ('feedback','alternating','stream'):
        r = simulate_decode(65, 16, mode, H=8, trace=True)
        states = [a['token'] for a in r['trace'] if a['event']=='state_ready']
        assert states == list(range(65))
        (OUT / (mode+'.json')).write_text(json.dumps(r, indent=2), encoding='utf8')
        print(mode, r['cycles'], 'cycles in 8-head tail case')


if __name__ == '__main__':
    main()
