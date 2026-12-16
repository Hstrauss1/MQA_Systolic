"""Synthetic FCFS aggregate memory channel for carry and replay experiments.

All times are integer cycle boundaries. Bytes/cycle is peak aggregate payload
bandwidth. These defaults are uncalibrated hypotheses, not device timings.

Every nonempty reserve() serializes a contiguous byte request in invocation
order. It occupies the channel for direction changes, row opens and data.
The fixed response latency applies after service, so subsequent requests may
proceed while earlier responses are outstanding. Callers must pass a prior
completion as earliest when a true data dependency requires it.
"""


class CarryDram:
    """One open row, initially closed. Each transfer rounds out to bursts.

    Adjacent requests do not share bursts or fractional data beats. A row
    stays open across idle time and direction changes. There is no bank
    interleaving, refresh, controller reordering or outstanding-request cap.
    """

    __slots__ = (
        "bandwidth", "burst_bytes", "row_bytes", "open_cycles", "turn_cycles",
        "latency", "read_bytes", "write_bytes", "row_misses", "turns",
        "bus_free", "last_completion", "busy_cycles", "data_cycles",
        "_row", "_write", "_full_row_cycles",
    )

    def __init__(self, bandwidth, burst_bytes=64, row_bytes=8192, open_cycles=24,
                 turn_cycles=8, latency=40):
        if any(type(v) is not int or v <= 0 for v in (bandwidth, burst_bytes, row_bytes)):
            raise ValueError("bandwidth, burst_bytes and row_bytes must be positive integers")
        if row_bytes % burst_bytes:
            raise ValueError("a row must contain an integer number of bursts")
        if any(type(v) is not int or v < 0 for v in (open_cycles, turn_cycles, latency)):
            raise ValueError("cycle costs must be nonnegative integers")
        self.bandwidth = bandwidth
        self.burst_bytes = burst_bytes
        self.row_bytes = row_bytes
        self.open_cycles = open_cycles
        self.turn_cycles = turn_cycles
        self.latency = latency
        self._full_row_cycles = (row_bytes + bandwidth - 1) // bandwidth
        self.read_bytes = self.write_bytes = self.row_misses = self.turns = 0
        self.bus_free = self.last_completion = self.busy_cycles = self.data_cycles = 0
        self._row = self._write = None

    def reserve(self, earliest, offset, size, write):
        """Reserve [offset, offset+size) and return its completion, in O(1).

        earliest is a cycle, offset and size are bytes and write is boolean.
        A zero-length request returns earliest without touching any state.
        read_bytes and write_bytes report physical traffic after burst rounding.
        """
        if (type(earliest) is not int or type(offset) is not int or type(size) is not int
                or earliest < 0 or offset < 0 or size < 0 or type(write) is not bool):
            raise ValueError("expected nonnegative integer time, address, size and boolean write")
        if size == 0:
            return earliest

        burst = self.burst_bytes
        row = self.row_bytes
        bw = self.bandwidth
        start = offset - offset % burst
        stop = (offset + size + burst - 1) // burst * burst
        physical = stop - start
        first = start // row
        last = (stop - 1) // row
        misses = last - first + (first != self._row)
        turn = self._write is not None and write != self._write
        if first == last:
            data = (physical + bw - 1) // bw
        else:
            # Each row ends a data beat. Compress all interior rows into one
            # product even when the request spans millions of rows.
            head = (first + 1) * row - start
            tail = stop - last * row
            data = ((head + bw - 1) // bw + (last - first - 1) * self._full_row_cycles
                    + (tail + bw - 1) // bw)

        if write:
            self.write_bytes += physical
        else:
            self.read_bytes += physical
        self._write = write
        self._row = last
        self.row_misses += misses
        self.turns += turn
        self.data_cycles += data
        service = data + misses * self.open_cycles + turn * self.turn_cycles
        self.busy_cycles += service
        self.bus_free = max(earliest, self.bus_free) + service
        self.last_completion = self.bus_free + self.latency
        return self.last_completion
