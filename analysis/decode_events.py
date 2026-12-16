"""Event timing experiment for a single MQA decode query per head.

Call simulate_decode(T, columns, mode) or run with --self-test. Times denote
completion boundaries starting at zero. There is no dependency on SCALE-Sim.
This is a scheduling model, not an RTL, power, area or numerical simulation.

All schedules read Q once, read each K/V pair once and write O once. Cold
memory, ideal indexed delivery to columns and multicast across H heads, one
serial dot product per active PE and one state transfer per dependent update.
Final division, conversion, new KV appends, other layers and wire delays not
specified by the arguments are excluded. Equal frequency is assumed.

Each event represents the first head. Other heads use identical independent
resources, shifted by row_skew cycles per row. Barriers and storage estimates
include the last head. The feedback link is shared by all heads.
"""

import argparse
import heapq
import json


def _ceil(n, d):
    return (n + d - 1) // d


def simulate_decode(T=8192, columns=2048, mode="feedback", *, H=64, d=128,
                    bytes_per_element=2, state_bytes_per_element=4,
                    bandwidth=512, feedback_bandwidth=512, upper_width=128,
                    exp_latency=4, row_skew=1, hop_cycles=1, trace=False,
                    overlap_refill=False, lower_macs_per_pe=1, turn_cycles=0):
    """Return integer cycle and resource counts plus an optional event trace.

    * feedback: each tile runs left to right. After all heads finish, send
      their state over a packed feedback bus, then refill the next tile.
    * alternating: reverse physical column order on odd passes. Keep Q and
      state at the edge just reached. Requires reversible routing, storage
      and indexed KV placement. turn_cycles charges a direction-change delay.
    * stream: one upper unit per head and rotating dot accumulators. Q stays
      local, KV pairs stream through bounded storage. Columns are ignored.

    Bandwidths are bytes per cycle. State consists of d unnormalized output
    elements plus max and denominator. Forwarding this state continues the
    recurrence without a separate merge operation. The default uses a single
    buffer with a full refill before each tile. overlap_refill=True allows
    staggered delivery into distinct columns while Q propagates in that tile.
    No pass overlaps another. Additional lower MACs in the arrays count toward
    provisioned resources but cannot help this one-query serial-dot schedule.
    kv_storage_bytes counts shared payload capacity, state_bytes counts the
    logical live state across heads. Neither includes register replication,
    ports or interconnect. refill_cycles counts busy DRAM cycles even where
    overlapped. feedback_cycles counts bus traffic only.
    """
    if mode not in ("feedback", "alternating", "stream"):
        raise ValueError("mode must be feedback, alternating or stream")
    sizes = (T, columns, H, d, bytes_per_element, state_bytes_per_element,
             bandwidth, feedback_bandwidth, upper_width, hop_cycles,
             lower_macs_per_pe)
    if any(type(x) is not int or x < 1 for x in sizes):
        raise ValueError("dimensions, widths, bandwidths and hops must be positive integers")
    if any(type(x) is not int or x < 0 for x in (exp_latency, row_skew, turn_cycles)):
        raise ValueError("latency, skew and turn delay must be nonnegative integers")

    pair = 2 * d * bytes_per_element
    q_bytes = H * d * bytes_per_element
    state = H * (d + 2) * state_bytes_per_element
    upper = exp_latency + _ceil(3 * d, upper_width)
    skew = (H - 1) * row_skew
    io = _ceil(q_bytes, bandwidth)
    streaming = mode == "stream"
    width = T if streaming else columns
    passes = _ceil(T, width)
    # A stream transfer is one separately addressed pair. Array refills are
    # packed bursts. Pace the stream so the upper unit never backs up.
    transfer = _ceil(pair, bandwidth)
    spacing = max(transfer, upper)
    rotating = min(T, _ceil(d, spacing))
    slots = min(T, _ceil(transfer + d + upper + skew, spacing))
    pe_count = H if streaming else H * columns
    boundary = _ceil(state, feedback_bandwidth) if mode == "feedback" else 0
    turn = turn_cycles if mode == "alternating" else 0
    events = []

    def record(time, kind, **details):
        if trace:
            events.append(dict(cycle=time, event=kind, **details))

    now = io
    record(now, "queries_loaded")
    first_score = None
    refill = 0
    updates = 0
    for p in range(passes):
        base = p * width
        size = min(width, T - base)
        reverse = mode == "alternating" and p % 2 == 1
        start = now
        record(start, "pass_start", pass_index=p, length=size, reverse=reverse)
        burst = _ceil(size * pair, bandwidth)
        refill += transfer * size if streaming else burst
        # Earliest launch that guarantees every serial MAC will find K and V
        # resident at its arrival. With a linear burst, the maximum delay is
        # at the first or last column (rounded up to a whole cycle).
        launch = max(transfer, burst - (size-1) * hop_cycles) if overlap_refill else burst
        pending = [(start + transfer, "kv_ready", 0)]
        lane_free = [start] * rotating if streaming else []
        pair_free = [start] * slots if streaming else []
        # The first head waits for both the previous state and current score.
        scores = set()
        next_update = 0
        busy = False
        while pending:
            time, kind, j = heapq.heappop(pending)
            physical = j % slots if streaming else (columns-1-j if reverse else j)
            if trace:
                record(time, kind, pass_index=p, token=base+j, slot=physical)
            if kind == "kv_ready":
                if streaming:
                    lane = j % rotating
                    assert lane_free[lane] <= time
                    assert pair_free[physical] <= time - transfer
                    lane_free[lane] = time + d
                    # The last head must finish before this slot is overwritten.
                    pair_free[physical] = time + d + upper + skew
                    begin = time
                else:
                    begin = start + launch + j * hop_cycles
                    assert begin >= time
                heapq.heappush(pending, (begin + d, "score_ready", j))
                if j + 1 < size:
                    offset = ((j+1)*spacing + transfer if streaming
                              else _ceil((j+2)*pair, bandwidth))
                    heapq.heappush(pending, (start + offset, "kv_ready", j+1))
            elif kind == "score_ready":
                if first_score is None:
                    first_score = time
                scores.add(j)
            else:
                assert kind == "state_ready" and busy and j == next_update
                busy = False
                next_update += 1
                updates += 1
            if not busy and next_update in scores:
                scores.remove(next_update)
                busy = True
                heapq.heappush(pending, (time + upper, "state_ready", next_update))
        assert next_update == size and not scores and not busy
        now = time + skew
        record(now, "all_heads_done", pass_index=p)
        if p + 1 < passes:
            now += boundary + turn
            record(now, "feedback_done" if boundary else "edge_turn", pass_index=p)
    assert updates == T
    now += io
    record(now, "output_written")
    return dict(mode=mode, T=T, columns=None if streaming else columns,
                cycles=now, passes=passes, dram_bytes=2*q_bytes + T*pair,
                refill_cycles=refill, feedback_bytes=state*(passes-1) if boundary else 0,
                feedback_cycles=boundary*(passes-1), turn_cycles_total=turn*(passes-1),
                first_score_cycle=first_score,
                pe_count=pe_count, lower_macs=H*rotating if streaming else pe_count*lower_macs_per_pe,
                upper_lanes=pe_count*upper_width,
                kv_storage_bytes=pair*(slots if streaming else columns),
                state_bytes=state, query_bytes=q_bytes, score_count=updates*H,
                upper_cycles=upper, trace=events)


def _tests():
    for t, c in [(1, 8), (13, 4), (16, 4), (8192, 2048)]:
        p = _ceil(t, c)
        a = simulate_decode(t, c, "alternating", trace=t < 100)
        f = simulate_decode(t, c, "feedback")
        s = simulate_decode(t, c, "stream")
        assert f["cycles"] - a["cycles"] == (p-1)*65
        assert simulate_decode(t, c, "alternating", turn_cycles=65)["cycles"] == f["cycles"]
        assert a["cycles"] == 64 + t + 7*t + p*(128+63)
        assert s["cycles"] == 64 + 1 + 128 + 7*t + 63
        assert a["dram_bytes"] == f["dram_bytes"] == s["dram_bytes"]
        if a["trace"]:
            states = [e for e in a["trace"] if e["event"] == "state_ready"]
            assert [e["token"] for e in states] == list(range(t))
            if t == 13:
                assert [e["slot"] for e in states] == [0,1,2,3,3,2,1,0,0,1,2,3,3]
    for bw in (1, 73, 512, 4096):
        for mode in ("feedback", "alternating", "stream"):
            x = simulate_decode(29, 6, mode, H=3, d=11, bandwidth=bw, trace=True)
            y = simulate_decode(29, 6, mode, H=3, d=11, bandwidth=bw, overlap_refill=True)
            assert y["cycles"] <= x["cycles"]
            assert y["cycles"] * bw >= y["dram_bytes"]
            times = [e["cycle"] for e in x["trace"]]
            assert times == sorted(times)
    print("Passed decode timing, tail coverage, traffic and event-order checks.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true")
    cli.add_argument("--tokens", type=int, default=13)
    cli.add_argument("--columns", type=int, default=4)
    cli.add_argument("--mode", choices=("feedback", "alternating", "stream"), default="alternating")
    cli.add_argument("--trace", action="store_true")
    cli.add_argument("--overlap-refill", action="store_true")
    cli.add_argument("--turn-cycles", type=int, default=0)
    args = cli.parse_args()
    if args.self_test:
        _tests()
    else:
        print(json.dumps(simulate_decode(args.tokens, args.columns, args.mode, trace=args.trace,
                                         overlap_refill=args.overlap_refill,
                                         turn_cycles=args.turn_cycles), indent=2))
