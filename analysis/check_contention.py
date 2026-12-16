"""Deterministic checks for the synthetic time-varying channel and its consumers."""
import random
import unittest

from adaptive_prefill import Machine, SELECT, simulate
from carry_dram import CarryDram
from experiment_contention import JobChannel, run_case
from variable_dram import VariableDram


class CalendarTests(unittest.TestCase):
    def test_crossing_inside_one_burst_stream(self):
        bus = VariableDram(8, phase=3, open_cycles=0, latency=0, turn_cycles=0)
        # 128 bytes in cycle 0, then 512 at cycle 1, then one final beat.
        self.assertEqual(bus.reserve(0, 0, 704, False), 3)
        self.assertEqual(bus.data_capacity, 1152)
        self.assertEqual(bus.reserve(5, 0, 640, False), 10)
        self.assertEqual(bus.capacity(-8, 0), 4*(128+512))

    def test_constant_regime_matches_every_counter(self):
        rng = random.Random(99)
        for rate in (17, 128, 512):
            bus = VariableDram(10, phase=-23, low=rate, high=rate)
            fixed = CarryDram(rate)
            for _ in range(800):
                args = (max(0, bus.bus_free + rng.randint(-80, 80)),
                        rng.randrange(65536), rng.randrange(65536), bool(rng.getrandbits(1)))
                self.assertEqual(bus.reserve(*args), fixed.reserve(*args))
                for attr in ('bus_free', 'last_completion', 'busy_cycles', 'data_cycles',
                             'read_bytes', 'write_bytes', 'turns', 'row_misses'):
                    self.assertEqual(getattr(bus, attr), getattr(fixed, attr))
                self.assertEqual(bus.data_capacity, rate*bus.data_cycles)

    def test_tick_oracle(self):
        rng = random.Random(4321)
        for _ in range(16):
            period, phase = 2*rng.randint(1, 300), rng.randint(-8192, 8192)
            bus = VariableDram(period, phase, row_bytes=1024)
            free = traffic = cap = cycles = 0
            active = prev = None
            for _ in range(200):
                earliest = max(0, free + rng.randint(-60,60))
                addr, size = rng.randrange(16384), rng.randint(1,8192)
                write = bool(rng.getrandbits(1))
                free = max(free, earliest)
                if prev is not None and prev != write:
                    free += 8
                prev = write
                by_row = {}
                for offset in range(addr//64*64, addr+size, 64):
                    row = offset//1024
                    by_row[row] = by_row.get(row,0) + 64
                    traffic += 64
                for row, payload in by_row.items():
                    if active != row:
                        free += 24
                        active = row
                    while payload > 0:
                        rate = 128 if (free+phase)%period < period//2 else 512
                        payload -= rate
                        cap += rate
                        cycles += 1
                        free += 1
                self.assertEqual(bus.reserve(earliest, addr, size, write), free+40)
                self.assertEqual(bus.read_bytes+bus.write_bytes, traffic)
                self.assertEqual(bus.data_cycles, cycles)
                self.assertEqual(bus.data_capacity, cap)
                self.assertLessEqual(traffic, cap)

    def test_constant_job_replay(self):
        for rate in (128,512):
            m = Machine(tokens=257, cols=65, heads=16, carry_mib=1, bandwidth=rate)
            for policy, split in ((0,False),(1,False),(2,False),(2,True)):
                gold = simulate(m, policy, split_q=split)
                # Job finishes before the next change of bandwidth.
                phase = 0 if rate == 128 else 2**30
                bus = JobChannel(m, 2**31, phase)
                self.assertEqual(simulate(m, policy, split_q=split, dram=bus), gold)
                charged = JobChannel(m, 2**31, phase, SELECT)
                result = simulate(m, policy, split_q=split, dram=charged)
                self.assertEqual(result['cycles'], gold['cycles']+SELECT)
                self.assertEqual(charged.observed, bus.observed)

    def test_control_is_causal(self):
        m = Machine(tokens=1025, cols=512, heads=32, carry_mib=8, macs=8, banks=128)
        # Both jobs begin with identical KV bandwidth. Only the later portions
        # differ. The probe must make the same decision despite this.
        a = run_case(m, 2**24, 0)
        b = run_case(m, 2**24, 2**23-4096)
        self.assertEqual(a['observed'], b['observed'])
        self.assertEqual(a['probe_policy'], b['probe_policy'])
        self.assertNotEqual(a['probe'], b['probe'])

    def test_invalid_calendar_and_noop(self):
        for period in (-2, 0, 5):
            with self.assertRaises(ValueError):
                VariableDram(period)
        bus = VariableDram(2)
        self.assertEqual(bus.reserve(5, 11, 0, False), 5)
        self.assertEqual(bus.last_completion, 0)


if __name__ == '__main__':
    unittest.main()
