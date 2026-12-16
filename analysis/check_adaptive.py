"""Regression checks and numerical replay of issued DMA addresses."""
import random
import unittest

from adaptive_prefill import Machine, INVALID, choose, divup, plan, simulate


class AdaptiveTests(unittest.TestCase):
    def test_capacity_and_ties(self):
        m = Machine(tokens=75, cols=13, carry_mib=0)
        selected, scores = choose(m)
        self.assertEqual((selected, *scores[1:]), (0, INVALID, INVALID))
        self.assertIsNone(simulate(m, 1))
        self.assertEqual(simulate(m, 0)['sram_bytes'], 0)
        m = Machine(tokens=13, cols=13, carry_mib=0)
        self.assertEqual(choose(m)[0], 0)
        self.assertEqual(len({simulate(m, i)['cycles'] for i in range(3)}), 1)

    def test_wait_accounting(self):
        m = Machine(tokens=6, cols=6, heads=1, bandwidth=1, batch=1, fifo=1,
                    latency=0, open_cycles=0, turn_cycles=0)
        r = simulate(m, 0)
        self.assertEqual(r['input_wait'], 2200)
        self.assertEqual(r['cycles'], 5902+256)
        self.assertEqual(r['freeze_cycles'], 400)

    def test_random_traffic(self):
        rng = random.Random(1009)
        for _ in range(75):
            m = Machine(tokens=rng.randint(1, 350), cols=rng.randint(5, 120),
                        heads=rng.choice([1, 7, 24, 64]), carry_mib=1,
                        banks=rng.choice([3, 16, 64]), batch=rng.randint(1, 8),
                        fifo=rng.randint(1, 4), bandwidth=rng.choice([32, 512]))
            packets = sum(1+i//m.cols for i in range(m.tokens))
            for p in range(3):
                trace = []
                r = simulate(m, p, trace)
                self.assertEqual(r['packets'], packets)
                self.assertEqual(r['cycles'], max(row[1] for row in trace))
                self.assertEqual([e[0] for e in trace], sorted(e[0] for e in trace))
                self.assertGreaterEqual(r['cycles'], r['dram_busy'])
                self.assertGreaterEqual(r['cycles']*m.port, r['sram_bytes'])
                if p == 0:
                    evicted = sum(max(0, m.tokens-i-m.slots(0))
                                  for i in range(m.cols, m.tokens, m.cols))
                    self.assertEqual(r['spill_bytes'], 2*evicted*m.state)
                if p == 2:
                    split = simulate(m, 2, split_q=True)
                    self.assertEqual(r['dram_bytes'], split['dram_bytes'])
                    self.assertLessEqual(split['sram_bytes'], r['sram_bytes'])

    def test_replay(self):
        # Follow the event trace's actual SRAM and DRAM address ranges.
        # One representative head, short final tile, group and spill edges.
        import numpy as np
        m = Machine(tokens=385, cols=65, heads=8, carry_mib=1, batch=7)
        n = m.tokens
        rng = np.random.default_rng(411)
        q,k,v = rng.normal(size=(3,n,128)).astype(np.float16).astype(np.float32)
        dense = q.astype(float) @ k.astype(float).T / np.sqrt(128)
        dense[np.triu_indices(n, k=1)] = -np.inf
        soft = np.exp(dense - dense.max(1, keepdims=True))
        gold = (soft @ v.astype(float))/soft.sum(1, keepdims=True)
        qb = divup(n*512, m.row_bytes)*m.row_bytes
        ob = qb + divup(n*m.q, m.row_bytes)*m.row_bytes
        for policy in range(3):
            events = []
            simulate(m, policy, events)
            tiles = iter(plan(m, policy))
            memory, pending = {}, {}
            out = np.full_like(q, np.nan)
            record = m.state + (m.q if policy == 2 else 0)
            for at, end, kind, addr, size, write in events:
                if kind == 'kv':
                    self.assertFalse(pending)
                    t = next(tiles)
                    self.assertEqual((addr, size), (512*t.start, 512*(t.stop-t.start)))
                    consumed = produced = t.lo
                    continue
                if kind == 'q':
                    self.assertEqual(addr, qb+consumed*m.q)
                    count = size//m.q
                    if t.start:
                        continue
                elif kind == 'o':
                    self.assertEqual(addr, ob+produced*m.q)
                    count = size//m.q
                else:
                    count = size//(record if kind=='local' else m.state)
                for j in range(count):
                    address = (kind, addr+j*(record if kind=='local' else m.state))
                    if write:
                        state = pending.pop(produced)
                        if kind == 'o':
                            self.assertTrue(np.isnan(out[produced]).all())
                            out[produced] = state[2]/state[1]
                        else:
                            memory[address] = (end, produced, t.stop, state)
                        produced += 1
                        continue
                    if t.start:
                        when, idx, prefix, (high, z, u, query) = memory.pop(address)
                        self.assertLessEqual(when, at)
                        self.assertEqual((idx, prefix), (consumed, t.start))
                    else:
                        high, z, u, query = -np.inf, 0, 0, q[consumed]
                    valid = slice(t.start, min(consumed+1, t.stop))
                    x = k[valid] @ query / np.float32(np.sqrt(128))
                    new = max(high, x.max())
                    a, b = np.exp(high-new), np.exp(x-new)
                    pending[consumed] = (new, a*z+b.sum(), a*u+b@v[valid], query)
                    consumed += 1
            self.assertFalse(memory or pending)
            self.assertIsNone(next(tiles, None))
            np.testing.assert_allclose(out, gold, atol=1e-4, rtol=1e-4)
            print('Policy', policy, 'max absolute error', np.max(abs(out-gold)))


if __name__ == '__main__':
    unittest.main()
