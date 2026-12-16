"""Host scheduling and finite-buffer event simulation for causal MQA prefill.

Scores depend only on geometry and the declared machine. No simulated cycle
counts are consulted by choose(). Times are exclusive completion boundaries.
"""
from collections import deque
from dataclasses import dataclass
from math import gcd

from carry_banks import CarryBanks
from carry_dram import CarryDram
from experiment_carry import rectangles

NAMES = ('spill', 'group', 'hybrid')
INVALID = (1 << 64) - 1
SELECT = 4  # three cost beats and result consumption


def divup(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class Machine:
    tokens: int = 8192
    cols: int = 2048
    heads: int = 64
    macs: int = 16
    bandwidth: int = 512
    carry_mib: int = 32
    banks: int = 64
    bank_bytes: int = 16
    row_bytes: int = 65536
    open_cycles: int = 24
    turn_cycles: int = 8
    latency: int = 40
    batch: int = 4
    fifo: int = 2
    launch: int = 14
    upper: int = 7

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in vars(self).values()):
            raise ValueError('Expected nonnegative integers')
        if min(self.tokens, self.cols, self.heads, self.macs, self.bandwidth,
               self.banks, self.bank_bytes, self.row_bytes, self.batch, self.fifo,
               self.upper) < 1 or self.macs > 128 or self.row_bytes % 64:
            raise ValueError('Invalid hardware or problem dimensions')

    @property
    def q(self):
        return self.heads * 128 * 2

    @property
    def state(self):
        return self.heads * 130 * 4

    @property
    def port(self):
        return self.banks * self.bank_bytes

    @property
    def capacity(self):
        return (self.carry_mib << 20) // self.port * self.port

    @property
    def ii(self):
        return max(divup(128, self.macs), self.upper)

    def depth(self, width):
        return 128 + (width + self.heads - 1) * self.ii

    def slots(self, policy):
        return self.capacity // (self.state + (self.q if policy == 2 else 0))


@dataclass(frozen=True)
class Tile:
    lo: int
    hi: int
    start: int
    stop: int
    local: int  # all surviving queries >= local occupy stable SRAM slots


def plan(m, policy):
    if policy not in range(3):
        raise ValueError('Unknown policy')
    kept = m.slots(policy)
    if policy and kept == 0 and m.tokens > m.cols:
        return
    lengths = [min(m.cols, m.tokens-i) for i in range(0, m.tokens, m.cols)]
    for lo, hi, start, stop in rectangles(lengths, kept if policy else m.tokens):
        if start == 0:
            # First-pass finishers never occupy a slot. Spill keeps the
            # longest-lived suffix resident throughout the entire scan.
            local = max(lo, stop, hi-kept)
        yield Tile(lo, hi, start, stop, local)


def estimate(m, policy, fragmented=True):
    """Fast per-tile cost. Count streams, approximate steady state by a roofline.

    A long wavefront separates most read and write traffic. Estimate the
    non-overlapped prefix/suffix from the fraction of the scan in flight.
    """
    total = 0
    for tile in plan(m, policy):
        n = tile.hi - tile.lo
        width = tile.stop - tile.start
        depth = m.depth(width)
        done = max(0, min(tile.hi, tile.stop) - tile.lo)
        local_in = max(0, tile.hi-max(tile.lo, tile.local)) if tile.start else 0
        local_out = max(0, tile.hi-max(tile.stop, tile.local))
        ext_in = (n if tile.start else 0) - local_in
        ext_out = n - done - local_out
        record = m.state + (m.q if policy == 2 else 0)
        reads = (n if policy != 2 or not tile.start else 0)*m.q + ext_in*m.state
        writes = done*m.q + ext_out*m.state

        def service(size):
            return divup(size, m.bandwidth) + divup(size, m.row_bytes)*m.open_cycles

        read_time, write_time = service(reads), service(writes)
        if fragmented:
            # Estimate stream switches from DMA block counts. Alternating Q
            # and state destroys row locality even before outputs appear.
            span = max(n*m.ii, read_time, write_time,
                       divup(max(local_in, local_out)*record, m.port))
            overlap = max(0, span-depth)
            qr = divup(n, m.batch) if reads else 0
            sr = divup(ext_in, m.batch)
            sw = divup(ext_out, m.batch)
            ow = divup(done, m.batch)
            switches = min(qr, sw+ow)*overlap//span

            def reopen(count, stride):
                # Fraction of block boundaries that land inside a row
                # over one full period of the address stride.
                aligned = gcd(m.row_bytes, m.batch*stride)
                return count*(m.row_bytes-aligned)*m.open_cycles//m.row_bytes

            read_time += reopen(max(sr, switches), m.q) + reopen(sr, m.state)
            state_changes = min(sw, switches)
            write_time += reopen(state_changes, m.state) + reopen(switches-state_changes, m.q)
            write_time += 2*switches*m.turn_cycles
        load = max(read_time, divup(local_in*record, m.port))
        save = max(write_time, divup(local_out*record, m.port))
        pipe = depth + (n-1)*m.ii
        span = max(load, save, n*m.ii)
        # Bound the shared-bus cost from below by the sum of both streams.
        shared = max(read_time+write_time,
                     divup((local_in+local_out)*record, m.port))
        gap = min(depth, span)
        streamed = max(span + depth, shared + max(0, depth-span),
                       load + save + depth - gap)
        total += service(width*512) + m.latency + m.launch + max(pipe, streamed)
    return min(total, INVALID-1) if total else INVALID


def choose(m):
    estimates = tuple(estimate(m, p) for p in range(3))
    return min(range(3), key=estimates.__getitem__), estimates


def simulate(m, policy, trace=None, *, split_q=False, dram=None):
    """Discrete events for one machine, using fixed-size DMA blocks.

    Each input holds Q and optional previous state. Release its FIFO slot
    into a separate launch register when the first query issues. An elastic
    wavefront freezes globally if the egress FIFO cannot accept a block.
    """
    ram = CarryBanks(m.banks, m.bank_bytes, m.capacity)
    if dram is None:
        dram = CarryDram(m.bandwidth, row_bytes=m.row_bytes, open_cycles=m.open_cycles,
                         turn_cycles=m.turn_cycles, latency=m.latency)
    q, state, n = m.q, m.state, m.tokens
    record = state + (q if policy == 2 else 0)
    if split_q and policy != 2:
        raise ValueError('Only hybrid has a local Q field')
    # Row-aligned, disjoint backing regions. Same query index on every pass.
    kbase = 0
    qbase = divup(n*512, m.row_bytes)*m.row_bytes
    obase = qbase + divup(n*q, m.row_bytes)*m.row_bytes
    sbase = obase + divup(n*q, m.row_bytes)*m.row_bytes
    now = groups = tiles = freezes = logical = input_wait = 0
    completed = spill_in = spill_out = packets = kv = q_reads = 0
    peak = 0

    def request(device, at, addr, size, kind, write=False):
        nonlocal logical
        end = device.reserve(at, addr, size, write)
        if device is dram:
            logical += size
        if trace is not None:
            trace.append((at, end, kind, addr, size, int(write)))
        return end

    def local_access(at, lo, count, write):
        slot = lo-t.local
        if not split_q:
            return request(ram, at, slot*record, count*record, 'local', write)
        end = request(ram, at, slot*state, count*state, 'local', write)
        if not write or not t.start:
            addr = m.slots(policy)*state + slot*q
            end = max(end, request(ram, at, addr, count*q, 'cached_q', write))
        return end

    for t in plan(m, policy):
        tiles += 1
        groups += int(t.start == 0)
        width = t.stop - t.start
        kv += width*512
        depth = m.depth(width)
        peak = max(peak, max(0, t.hi-t.local)*record)
        now = request(dram, now + m.launch, kbase + 512*t.start, width*512, 'kv')
        # Split blocks at address-space boundaries and final outputs.
        ready, flight, writes = deque(), deque(), deque()
        next_q = t.lo
        launch = now
        stalled = 0

        def prefetch(at):
            nonlocal next_q, spill_in, packets, q_reads
            lo = next_q
            hi = min(lo+m.batch, t.hi)
            if lo < t.stop:
                hi = min(hi, t.stop)
            if lo < t.local:
                hi = min(hi, t.local)
            count = hi-lo
            packets += count
            end = at
            if policy != 2 or not t.start:
                end = request(dram, at, qbase+lo*q, count*q, 'q')
                q_reads += count*q
            if t.start:
                if lo >= t.local:
                    ret = local_access(at, lo, count, False)
                else:
                    ret = request(dram, at, sbase+lo*state, count*state, 'spill')
                    spill_in += count*state
                end = max(end, ret)
            ready.append((end, lo, count))
            next_q = hi

        while len(ready) < m.fifo and next_q < t.hi:
            prefetch(now)
        while ready or flight:
            issue = max(ready[0][0], launch) if ready else float('inf')
            retire = flight[0][0] + stalled if flight else float('inf')
            if retire <= issue:
                _, lo, count = flight.popleft()
                if len(writes) == m.fifo:
                    delay = max(0, writes.popleft()-retire)
                    stalled += delay
                    if ready:
                        input_wait += max(0, retire-launch)
                    launch = max(launch, retire) + delay
                    retire += delay
                if lo < t.stop:
                    end = request(dram, retire, obase+lo*q, count*q, 'o', True)
                    completed += count
                elif lo >= t.local:
                    end = local_access(retire, lo, count, True)
                else:
                    end = request(dram, retire, sbase+lo*state, count*state, 'spill', True)
                    spill_out += count*state
                writes.append(end)
                now = max(now, end)
            else:
                _, lo, count = ready.popleft()
                input_wait += issue-launch
                launch = issue + count*m.ii
                flight.append((launch-m.ii+depth-stalled, lo, count))
                if next_q < t.hi:
                    prefetch(issue)
        freezes += stalled
    if not tiles:
        return None
    assert completed == n and peak <= m.capacity
    assert spill_in == spill_out
    if split_q:
        assert ram.write_bytes == (packets-n)*state + max(0,n-m.cols)*q
    else:
        assert ram.read_bytes == ram.write_bytes
    assert spill_in == 0 or policy == 0
    assert q_reads == (n if policy == 2 else packets)*q
    assert logical == kv + q_reads + n*q + spill_in + spill_out
    assert ram.read_bytes == ((packets-n)-spill_in//state)*record
    assert dram.busy_cycles <= now and dram.last_completion <= now
    assert dram.read_bytes + dram.write_bytes >= logical
    return dict(cycles=now, groups=groups, tiles=tiles, packets=packets,
                kv_bytes=kv, q_bytes=q_reads, peak_bytes=peak,
                spill_bytes=spill_in+spill_out, logical_bytes=logical,
                dram_bytes=dram.read_bytes+dram.write_bytes, turns=dram.turns,
                misses=dram.row_misses, dram_busy=dram.busy_cycles,
                sram_bytes=ram.read_bytes+ram.write_bytes, bank_wait=ram.conflict_cycles,
                freeze_cycles=freezes, input_wait=input_wait)
