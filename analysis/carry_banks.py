"""Reservation model for the on-chip running attention state.

Line i is stored in bank i % banks. Each bank accepts one line read OR one
masked line write per cycle, including partial lines. Different banks can
start independently. The controller preserves call order within each bank,
so a later request cannot fill idle gaps in an earlier reservation. Issue
in arbitration order, with earliest set to the data-ready cycle. The caller
owns address allocation and any dependencies between requests.

Completion is exclusive. For example, a single line issued at cycle 7 is
available at cycle 8. Byte counters count payload. conflict_cycles sums
per-request delays over isolated service for the same alignment and size.
Overlapping waits can count twice. Use returned completions for timing.
This model omits interconnect latency, read-modify-write and turnaround.
"""


class CarryBanks:
    """Single-port SRAM banks with equal depth and round-robin line striping."""

    def __init__(self, banks: int, bank_bytes: int, capacity_bytes: int):
        if any(type(v) is not int for v in (banks, bank_bytes, capacity_bytes)):
            raise TypeError("Bank count, line bytes and capacity must be integers")
        if banks <= 0 or bank_bytes <= 0 or capacity_bytes < 0:
            raise ValueError("Bank count and line bytes must be positive, capacity nonnegative")
        self.banks = banks
        self.bank_bytes = bank_bytes
        stripe = banks * bank_bytes
        self.capacity_bytes = capacity_bytes // stripe * stripe
        self.read_bytes = self.write_bytes = self.conflict_cycles = 0

        # Free time of bank i is max(_floor, _shift + _extra[i]).
        # A complete stripe advances all banks without walking the array.
        # _latest is the maximum free time, including any partial stripes.
        self._floor = self._shift = self._latest = 0
        self._extra = [0] * banks

    def reserve(self, earliest: int, offset: int, size: int, write: bool) -> int:
        """Reserve the byte interval [offset, offset+size) and return its completion."""
        if type(earliest) is not int or type(offset) is not int or type(size) is not int:
            raise TypeError("Cycle, byte offset and size must be integers")
        if type(write) is not bool:
            raise TypeError("write must be a boolean")
        if earliest < 0 or offset < 0 or size < 0 or offset + size > self.capacity_bytes:
            raise ValueError("Invalid cycle or byte range outside usable carry capacity")
        if size == 0:
            return earliest
        if write:
            self.write_bytes += size
        else:
            self.read_bytes += size

        width = self.bank_bytes
        first = offset // width
        lines = (offset + size - 1) // width - first + 1
        full, tail = divmod(lines, self.banks)
        # Each bank receives 'full' lines. An additional 'tail' banks each
        # receive one more. Cost is constant for whole stripes or O(tail)
        # otherwise, independent of the number of full stripes.
        start = max(earliest, self._floor)
        done = earliest
        if full:
            self._shift += full
            self._floor = start + full
            done = max(earliest, self._latest) + full
        if tail:
            shift = self._shift
            minimum = start + full - shift
            extra = self._extra
            bank = first % self.banks
            last = minimum
            for _ in range(tail):
                end = max(minimum, extra[bank]) + 1
                extra[bank] = end
                last = max(last, end)
                bank += 1
                if bank == self.banks:
                    bank = 0
            done = max(done, shift + last)
        self._latest = max(self._latest, done)
        self.conflict_cycles += done - earliest - full - bool(tail)
        return done
