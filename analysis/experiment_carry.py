"""Price per-query state spills for the causal prefill grid, using a dedicated SRAM.

Retain complete tuples across all heads for as many queries as fit. The
queries with the longest remaining lifetimes stay local. Spill the rest to
the same DRAM link as Q/K/V/O, once out and once in at each boundary.
"""
import csv
from itertools import product
from pathlib import Path

from kv_reuse_model import kv_stationary_metrics
from kv_stationary_model import simulate_2d_kv_stationary_array

DATA = Path(__file__).resolve().parents[1] / 'results' / 'data'


def rectangles(lengths, kept):
    """Yield each group's active query interval and its current KV interval.

    Queries finishing in the first pass need no carry slots. Keep all of
    them in group zero. Every subsequent group fits in carry memory.
    """
    t = sum(lengths)
    if kept < 0 or (kept == 0 and len(lengths) > 1):
        raise ValueError('Multiple passes require at least one carry slot')
    start = 0
    while start < t:
        end = min(t, start + kept + (lengths[0] if start == 0 else 0))
        offset = 0
        for length in lengths:
            if offset >= end:
                break
            yield max(start, offset), end, offset, offset+length
            offset += length
        start = end


def replay(m, capacity, state_bytes, n, lmc):
    record = 64 * 130 * state_bytes
    kept = capacity // record
    lengths = m['pass_lengths']
    if kept == 0 and len(lengths) > 1:
        return None, None, None
    groups = cycles = traffic = queries = outputs = macs = 0
    for first, end, offset, stop in rectangles(lengths, kept):
        active = end - first
        finished = max(0, min(stop, end) - first)
        assert (active - finished) * record <= capacity
        step = simulate_2d_kv_stationary_array(
            64, stop-offset, 128, 64 << n, m['sub_array_cols'], 2,
            m['memory_bandwidth_bytes_per_cycle'], lower_mac_count=lmc,
            pe_mac_width=128, merge_extensions=n, query_tokens=active,
            output_tokens=finished, debug_cycles=0)
        groups += int(offset == 0)
        cycles += step['total_cycles'] + (m['reinject_cycles'] if offset else 0)
        traffic += step['total_dram_bytes']
        queries += step['query_reads_bytes']
        outputs += step['output_writes_bytes']
        macs += step['total_macs']
    assert queries == m['query_reads_bytes'] and outputs == m['output_writes_bytes']
    assert macs == m['total_macs'] and traffic >= m['total_dram_bytes']
    if groups == 1:
        assert cycles == m['total_cycles'] and traffic == m['total_dram_bytes']
    return groups, cycles, traffic


def price(m, capacity, state_bytes):
    bandwidth = m['memory_bandwidth_bytes_per_cycle']
    record = 64 * 130 * state_bytes
    kept = capacity // record
    active = m['T']
    prior = extra = shared = peak = service = 0
    for length, compute, memory in zip(m['pass_lengths'], m['compute_cycles_per_pass'],
                                       m['memory_cycles_per_pass'], strict=True):
        active -= length
        peak = max(peak, active * record)
        spilled = max(0, active - kept) * record
        current = (spilled + bandwidth - 1) // bandwidth
        # Prior pass spilled a contiguous region. Read it back this pass.
        shared += max(compute, memory + prior + current)
        service += prior + current
        extra += spilled * 2
        prior = current
    assert active == 0 and prior == 0
    # Sum service per direction, including partially filled final beats.
    # This grid has aligned base transfers. Spills can be unaligned.
    shared += m['total_merge_cycles'] + m['total_reinject_cycles']
    assert peak == m['peak_carry_bytes'] * state_bytes // 2
    if capacity == 0:
        assert extra == m['spill_read_write_bytes'] * state_bytes // 2
    if capacity >= peak:
        assert extra == 0 and shared == m['total_cycles']
    serial = m['total_cycles'] + service
    assert m['total_cycles'] <= shared <= serial
    assert service * bandwidth >= extra
    return peak, extra, shared, serial


def sweep():
    with (DATA / 'reuse_full_sweep.csv').open() as source:
        for r in csv.DictReader(source):
            bw, n, lmc, t, p = (int(r[k]) for k in ('BW','merge_n','lmc','T','P'))
            m = kv_stationary_metrics(64, t, 128, 64 << n, t // p >> n, 2, bw,
                                      lower_mac_count=lmc, pe_mac_width=128,
                                      merge_extensions=n, num_passes=p, causal=True,
                                      query_tokens=t)
            assert m['total_cycles'] == int(r['kv_cycles'])
            for state_bytes, mib in product((2, 4), (0, 8, 32, 128, 256)):
                peak, extra, shared, serial = price(m, mib * 2**20, state_bytes)
                groups, cycles, traffic = replay(m, mib * 2**20, state_bytes, n, lmc)
                yield dict(BW=bw, merge_n=n, lmc=lmc, T=t, P=p,
                           state_bits=8*state_bytes, carry_mib=mib, peak_bytes=peak,
                           spill_bytes=extra, dram_bytes=m['total_dram_bytes']+extra,
                           ideal_cycles=m['total_cycles'], shared_cycles=shared,
                           serial_cycles=serial,
                           replay_groups=groups, replay_cycles=cycles, replay_bytes=traffic,
                           shared_per_mac=round(int(r['flash_cycles'])*4096 /
                                                (shared*int(r['phys_macs'])), 5))


if __name__ == '__main__':
    rows = list(sweep())
    assert len(rows) == 7500
    with (DATA / 'carry_sensitivity.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'causal state-capacity estimates')
