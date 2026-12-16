"""Run with python -B analysis/check_carry_dram.py. Standard library only."""
import random
import unittest

from carry_dram import CarryDram


class CarryDramTests(unittest.TestCase):
    def test_outstanding_reads_and_bus_turns(self):
        d = CarryDram(512)
        # Cold open, one beat, forty cycles of pipelined latency.
        self.assertEqual(d.reserve(0, 0, 512, False), 65)
        self.assertEqual(d.bus_free, 25)
        self.assertEqual(d.reserve(0, 512, 512, False), 66)
        # Changing direction within the open row costs eight cycles.
        self.assertEqual(d.reserve(0, 1024, 8, True), 75)
        self.assertEqual(d.reserve(0, 8192, 8, True), 100)
        self.assertEqual(d.reserve(0, 8256, 8, False), 109)
        self.assertEqual((d.row_misses, d.turns, d.data_cycles), (2, 2, 5))
        self.assertEqual((d.read_bytes, d.write_bytes), (1088, 128))
        self.assertEqual(d.busy_cycles, 69)

    def test_issue_order_and_dependency(self):
        d = CarryDram(64)
        a = d.reserve(100, 0, 1, False)
        b = d.reserve(0, 1, 1, False)
        self.assertEqual((a, b), (165, 166))
        self.assertEqual(d.reserve(b, 2, 1, False), 207)
        self.assertEqual((d.bus_free, d.busy_cycles, d.read_bytes), (167, 27, 192))

    def test_no_op_does_not_change_the_open_row_or_direction(self):
        d = CarryDram(64)
        a = d.reserve(0, 63, 2, True)
        self.assertEqual(d.reserve(0, 65536, 0, False), 0)
        self.assertEqual(d.reserve(1000, 0, 0, False), 1000)
        self.assertEqual(d.last_completion, a)
        self.assertEqual(d.reserve(0, 0, 64, True), a+1)
        self.assertEqual((d.turns, d.row_misses, d.write_bytes), (0, 1, 192))

    def test_unaligned_row_spanning_and_edge(self):
        d = CarryDram(512, open_cycles=0, turn_cycles=0, latency=0)
        self.assertEqual(d.reserve(0, 8191, 2, False), 2)
        self.assertEqual((d.read_bytes, d.row_misses), (128, 2))
        self.assertEqual(d.reserve(0, 8192, 8192, False), 18)
        self.assertEqual(d.row_misses, 2)
        self.assertEqual(d.reserve(0, 16384, 512, True), 19)
        self.assertEqual((d.row_misses, d.turns), (3, 1))

    def test_large_extent(self):
        rows = 10**9
        d = CarryDram(512)
        self.assertEqual(d.reserve(0, 0, 8192*rows, False), rows*(24+16)+40)
        self.assertEqual(d.row_misses, rows)
        self.assertEqual(d.read_bytes, 8192*rows)

    def test_bad_inputs(self):
        for args in [(0,), (1, 0), (64, 64, 65), (1, 2, 2, -1), (1.5,)]:
            with self.assertRaises(ValueError):
                CarryDram(*args)
        d = CarryDram(64)
        for args in [(-1, 0, 1, False), (1, -1, 8, False), (1, 0, -8, False),
                     (1, 8, 8, 2), (0, 0, 0.5, True)]:
            with self.assertRaises(ValueError):
                d.reserve(*args)
        self.assertEqual(d.bus_free, 0)

    def test_slow_burst_oracle(self):
        """Enumerate individual physical bursts and group them by open row."""
        rng = random.Random(20261215)
        for _ in range(50):
            burst = rng.choice([8, 16, 64, 128])
            row = burst * rng.randrange(1, 32)
            bw = rng.choice([1, 17, 32, 64, 72, 257, 512])
            op, turn, tail = (rng.randrange(50) for _ in range(3))
            d = CarryDram(bw, burst, row, op, turn, tail)
            page = direction = None
            traffic = [0, 0]
            free = busy = beats = misses = turns = last = 0
            for _ in range(200):
                offset = rng.randrange(10*row)
                size = rng.choice([0, 1, burst, row, rng.randrange(8*row)])
                write = bool(rng.getrandbits(1))
                arrival = max(0, free + rng.randint(-100, 100))
                if size:
                    by_row = {}
                    addr = offset // burst * burst
                    while addr < offset + size:
                        index = addr // row
                        by_row[index] = by_row.get(index, 0) + burst
                        addr += burst
                    cost = 0
                    if direction is not None and direction != write:
                        cost += turn
                        turns += 1
                    direction = write
                    for index, payload in by_row.items():
                        if index != page:
                            page = index
                            misses += 1
                            cost += op
                        traffic[write] += payload
                        steps = -(-payload // bw)
                        cost += steps
                        beats += steps
                    busy += cost
                    free = max(free, arrival) + cost
                    last = free + tail
                actual = d.reserve(arrival, offset, size, write)
                self.assertEqual(actual, last if size else arrival)
                self.assertEqual((d.bus_free, d.last_completion, d.busy_cycles, d.data_cycles,
                                  d.row_misses, d.turns, d.read_bytes, d.write_bytes),
                                 (free, last, busy, beats, misses, turns, *traffic))


if __name__ == "__main__":
    unittest.main()
