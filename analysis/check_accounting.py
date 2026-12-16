"""Run with python -B analysis/check_accounting.py. No simulator or CSV needed."""

import itertools
import unittest

from kv_reuse_model import kv_stationary_metrics as reuse
from kv_stationary_model import simulate_2d_kv_stationary_array as simulate


def model(T=8192, passes=1, n=0, heads=64, **overrides):
    config = dict(
        H=heads, T=T, d=128, array_rows=heads * 2**n, array_cols=T,
        merge_extensions=n, num_passes=passes, lower_mac_count=16,
        pe_mac_width=128, bytes_per_element=2, memory_bandwidth_bytes_per_cycle=512,
    )
    config.update(overrides)
    return reuse(**config)


class AccountingTests(unittest.TestCase):
    def assert_consistent(self, r):
        self.assertEqual(sum(r["pass_lengths"]), r["T"])
        self.assertEqual(sum(r["memory_cycles_per_pass"]), r["memory_service_cycles"])
        self.assertEqual(sum(r["compute_cycles_per_pass"]), r["compute_cycles"])
        self.assertEqual(
            sum(r["causal_cycles_per_pass"]) + r["total_reinject_cycles"], r["total_cycles"])
        self.assertEqual(r["total_cycles_causal"], r["total_cycles"])
        self.assertEqual(r["total_cycles_multipass"], r["total_cycles"])
        self.assertEqual(
            r["kv_load_bytes"] + r["query_reads_bytes"] + r["output_writes_bytes"],
            r["total_dram_bytes"])
        self.assertGreaterEqual(
            r["memory_service_cycles"] * r["memory_bandwidth_bytes_per_cycle"],
            r["total_dram_bytes"])
        self.assertEqual(
            r["pipeline_fill_cycles"] + r["vertical_fill_cycles_total"]
            + r["steady_state_cycles"] + r["flush_cycles"], r["compute_cycles"])
        self.assertLessEqual(r["pe_utilization"], 1)
        self.assertGreater(r["pe_utilization"], 0)
        self.assertEqual(r["debug_trace"], [])

    def test_full_causal_grid(self):
        for bw, n, lmc, t, p in itertools.product(
            (512, 1024, 2048), (0, 3), (1, 2, 4, 8, 16),
            (512, 1024, 2048, 4096, 8192), (1, 2, 4, 8, 16)
        ):
            with self.subTest(bw=bw, n=n, lmc=lmc, t=t, p=p):
                c = t // p
                r = model(t, p, n, array_cols=c // 2**n, query_tokens=t, causal=True,
                          lower_mac_count=lmc, memory_bandwidth_bytes_per_cycle=bw)
                self.assert_consistent(r)
                self.assertEqual(r["sram_bytes"], 2 * c * 128 * 2)
                self.assertEqual(r["peak_carry_bytes"], (t-c)*64*130*2)
                self.assertEqual(r["spill_read_write_bytes"], t*(p-1)*64*130*2)
                self.assertEqual(r["memory_service_cycles"],
                                 (64*(t*(p+1)//2+t)+2*t)*128*2//bw)
                expected = sum(max(comp, mem) for comp, mem in zip(
                    r["compute_cycles_per_pass"], r["memory_cycles_per_pass"]))
                self.assertEqual(r["total_cycles"], expected + (p-1)*14)

    def test_decode_and_prefill(self):
        for p, dec, pre in ((1, 1056768, 532480), (4, 1081386, 925738)):
            r = model(passes=p)
            self.assert_consistent(r)
            self.assertEqual(r["total_cycles"], dec)
            self.assertEqual(r["output_writes_bytes"], 64*128*2)
            self.assertEqual(r["query_reads_bytes"], p*64*128*2)
            self.assertEqual(model(passes=p, causal=True, query_tokens=8192)["total_cycles"], pre)

    def test_batches_tails_and_merges(self):
        for causal, wavefront in itertools.product((True, False), repeat=2):
            r = model(10, 3, 1, heads=2, query_tokens=10, batch_size=3, array_cols=1,
                      memory_bandwidth_bytes_per_cycle=1, causal=causal, wavefront_fill=wavefront)
            self.assert_consistent(r)
            self.assertEqual(r["pass_lengths"], [4, 3, 3])
            self.assertEqual(r["token_tiles"], 6)
            self.assertEqual(r["memory_service_cycles"], r["total_dram_bytes"])
            self.assertEqual(r["kv_load_bytes"], 3*2*10*128*2)
            self.assertEqual(r["query_reads_bytes"], 3*2*(19 if causal else 30)*128*2)
            self.assertEqual(r["output_writes_bytes"], 3*2*10*128*2)

    def test_last_tile_uses_lane_tail(self):
        r = simulate(1, 10, 8, 2, 4, 2, 1, merge_extensions=1, debug_cycles=0)
        self.assertEqual(r["memory_service_cycles"], 352)
        self.assertEqual(r["token_tiles"], 2)
        self.assertEqual(r["compute_cycles"], (8 + 5*28) + (8 + 2*28))

    def test_generation_uses_decode_schedule(self):
        for p in (1, 4):
            r = model(passes=p, n=3, array_cols=1024//p, causal=True,
                      query_tokens=8192, generate_tokens=5)
            step = model(passes=p, n=3, array_cols=1024//p)
            self.assertEqual(r["total_generate_cycles"], r["total_cycles"] + 5*step["total_cycles"])
            expected = step["total_dram_bytes"] - (step["kv_load_bytes"] if p == 1 else 0)
            self.assertEqual(r["decode_dram_bytes_per_step"], expected)

    def test_reject_invalid_schedules(self):
        for p in (0, -1, 5, 1.5, True):
            with self.assertRaises(ValueError):
                model(T=4, passes=p)
        with self.assertRaises(ValueError):
            model(T=4, passes=2, causal=True, query_tokens=2)


if __name__ == "__main__":
    unittest.main()
