"""Replay the carry-channel rules with deterministic external bandwidth loss.

At absolute cycle t, (t + phase) modulo period selects a low first half and
high second half. The calendar advances through compute, stalls and latency.
Only data beats consume its capacity. No bank or vendor behavior is implied.
"""
from carry_dram import CarryDram


class VariableDram(CarryDram):
    """Same FCFS row and direction costs as CarryDram, plus varying data rate."""

    def __init__(self, period, phase=0, *, low=128, high=512, **kwargs):
        if (type(period) is not int or period < 2 or period % 2 or
                type(phase) is not int or type(low) is not int or
                type(high) is not int or not 0 < low <= high):
            raise ValueError('expected an even positive period, integer phase and positive rates')
        super().__init__(high, **kwargs)
        self.low, self.high = low, high
        self.period, self.half = period, period // 2
        self.phase = phase % period
        self.period_bytes = self.half * (low + high)
        self.data_capacity = 0

    def _prefix(self, t):
        periods, pos = divmod(t + self.phase, self.period)
        return periods*self.period_bytes + min(pos, self.half)*self.low + max(0, pos-self.half)*self.high

    def capacity(self, start, end):
        """Available bytes in [start, end), including any unused cycles."""
        if end < start:
            raise ValueError('backwards interval')
        return self._prefix(end) - self._prefix(start)

    def _data(self, time, size):
        # Invert the cumulative capacity curve in constant time for each row.
        # Use the last required byte so exact half/whole periods do not round up.
        base = self._prefix(time)
        turns, last = divmod(base + size - 1, self.period_bytes)
        cut = self.low*self.half
        if last < cut:
            length = last // self.low + 1
        else:
            length = self.half + (last-cut) // self.high + 1
        end = turns*self.period + length - self.phase
        self.data_cycles += end-time
        self.data_capacity += self._prefix(end)-base
        return end

    def reserve(self, earliest, offset, size, write):
        if (type(earliest) is not int or type(offset) is not int or type(size) is not int
                or earliest < 0 or offset < 0 or size < 0 or type(write) is not bool):
            raise ValueError('expected nonnegative integer time, address, size and boolean write')
        if not size:
            return earliest
        b = self.burst_bytes
        addr = offset - offset % b
        stop = (offset + size + b - 1) // b * b
        if write:
            self.write_bytes += stop - addr
        else:
            self.read_bytes += stop - addr
        start = time = max(earliest, self.bus_free)
        if self._write is not None and self._write != write:
            time += self.turn_cycles
            self.turns += 1
        self._write = write
        while addr < stop:
            row = addr // self.row_bytes
            if row != self._row:
                self.row_misses += 1
                time += self.open_cycles
                self._row = row
            limit = min(stop, (row+1)*self.row_bytes)
            time = self._data(time, limit-addr)
            addr = limit
        self.busy_cycles += time - start
        self.bus_free = time
        self.last_completion = time + self.latency
        return self.last_completion
