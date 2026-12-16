"""Run python -B analysis/check_carry_banks.py. Uses only the standard library."""

from random import Random
import unittest

from carry_banks import CarryBanks


class BankTests(unittest.TestCase):
    def test_disjoint_banks_and_same_bank_read_write(self):
        mem = CarryBanks(4, 8, 128)
        self.assertEqual(mem.reserve(5, 0, 8, True), 6)
        self.assertEqual(mem.reserve(5, 8, 8, True), 6)
        self.assertEqual(mem.reserve(5, 32, 8, False), 7)
        self.assertEqual(mem.reserve(5, 64, 8, True), 8)
        self.assertEqual((mem.read_bytes, mem.write_bytes, mem.conflict_cycles), (8, 24, 3))

    def test_independent_start_and_round_robin_wrap(self):
        mem = CarryBanks(4, 8, 128)
        # Bank 0 is busy, but banks 1..3 can accept their lines at cycle 0.
        self.assertEqual(mem.reserve(0, 0, 1, True), 1)
        self.assertEqual(mem.reserve(0, 0, 32, False), 2)
        self.assertEqual(mem.reserve(1, 8, 16, False), 2)
        # Crossing the line boundary between banks 3 and 0 takes two cycles
        # from cycle 1 due to contention at bank 0.
        self.assertEqual(mem.reserve(1, 31, 2, True), 3)
        self.assertEqual(mem.reserve(2, 24, 1, True), 3)
        self.assertEqual(mem.conflict_cycles, 2)

    def test_aligned_and_unaligned_access(self):
        mem = CarryBanks(4, 8, 256)
        self.assertEqual(mem.reserve(10, 0, 64, False), 12)
        self.assertEqual(mem.reserve(12, 1, 64, False), 15)
        self.assertEqual(mem.reserve(14, 8, 24, True), 15)
        self.assertEqual(mem.conflict_cycles, 0)
        self.assertEqual((mem.read_bytes, mem.write_bytes), (128, 24))

    def test_capacity_and_invalid_requests(self):
        mem = CarryBanks(3, 8, 71)
        self.assertEqual(mem.capacity_bytes, 48)
        self.assertEqual(mem.reserve(1, 48, 0, True), 1)
        self.assertEqual(mem.reserve(0, 47, 1, True), 1)
        for args in ((-1, 0, 1), (0, -1, 1), (0, 48, 1), (0, 40, 9), (0, 0, -1)):
            with self.assertRaises(ValueError):
                mem.reserve(*args, False)
        with self.assertRaises(TypeError):
            mem.reserve(0, 0, 0.5, False)
        self.assertEqual((mem.read_bytes, mem.write_bytes, mem.conflict_cycles), (0, 1, 0))
        for args in ((0, 8, 4), (1, 0, 6), (1, 2, -1)):
            with self.assertRaises(ValueError):
                CarryBanks(*args)
        self.assertEqual(CarryBanks(4, 8, 31).capacity_bytes, 0)

    def test_project_record_widths(self):
        for state_bytes in (2, 4):
            record = 64 * 130 * state_bytes
            mem = CarryBanks(8, 32, 32 * 2**20)
            duration = record // (8 * 32)
            self.assertEqual(mem.reserve(0, 0, record, True), duration)
            self.assertEqual(mem.reserve(0, record, record, False), 2 * duration)
            self.assertEqual(mem.conflict_cycles, duration)

    def test_against_line_by_line_reservations(self):
        rng = Random(8172)
        for banks, width in ((1, 2), (3, 5), (4, 16), (16, 8), (65, 64)):
            cap = 7 * banks * width
            mem = CarryBanks(banks, width, cap)
            free = [0] * banks
            totals = [0, 0]
            conflicts = 0
            for i in range(800):
                # Include idle gaps, contention, wraparound and non-monotone
                # data-ready times in a controller-ordered request stream.
                earliest = max(0, max(free) + rng.randint(-10, 4))
                offset = rng.randrange(cap)
                size = rng.randint(1, cap - offset)
                write = bool(i % 2)
                totals[write] += size
                visits = [0] * banks
                done = earliest
                for line in range(offset // width, (offset + size - 1) // width + 1):
                    b = line % banks
                    free[b] = max(free[b], earliest) + 1
                    done = max(done, free[b])
                    visits[b] += 1
                conflicts += done - earliest - max(visits)
                self.assertEqual(mem.reserve(earliest, offset, size, write), done)
                self.assertEqual(mem.conflict_cycles, conflicts)
                self.assertEqual([mem.read_bytes, mem.write_bytes], totals)


if __name__ == "__main__":
    unittest.main()
