"""Fixed-array multi-pass attention with ideal on-chip state retention.

Distribute T KV entries over P balanced passes. Causal prefill drops completed
queries after each pass. Every other workload scans all passes and emits its
final outputs only in the last one. DRAM charges Q reads on every active pass,
all distinct K/V entries once per sequence and one final write per query.

The boundary delay is the original constant analytical assumption. Report
required carry capacity and potential round-trip spill bytes separately. The
latency estimate excludes spill service and assumes adequate local bandwidth.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Dict

# ── Re-export unchanged helpers from the base model ──────────────────────────
from kv_stationary_model import (
    _queries_per_row,
    _compute_cycles_per_stage,
    _pipeline_phase_steps,
    _format_cycle_trace,
    simulate_2d_kv_stationary_array,
)


def kv_stationary_metrics(
    H: int,
    T: int,
    d: int,
    array_rows: int,
    array_cols: int,
    bytes_per_element: int,
    memory_bandwidth_bytes_per_cycle: int,
    exp_latency_cycles: int = 4,
    pe_mac_width: int = 1,
    lower_mac_count: int = 1,
    batch_size: int = 1,
    head_parallelism: int = 1,
    merge_extensions: int = 0,
    query_tokens: int = 1,
    generate_tokens: int = 0,
    num_passes: int = 1,
    causal: bool = False,
    wavefront_fill: bool = True,
) -> Dict[str, object]:
    """Return metrics for the requested schedule.

    Both legacy cycle aliases refer to this schedule. Call with causal=False
    for the dense comparator. Aggregate counters span all passes. First-tile
    latency and stage properties describe the first pass. For multi-pass
    designs array_cols is an upper bound on the provisioned sub-array width.
    The base model can internally tile an oversized pass at that width.
    Such internal tiles retain Q and state locally. Carry metrics apply at
    explicit pass boundaries only. Causal diagonal tiles cost full rectangles.
    """
    if type(num_passes) is not int or not 1 <= num_passes <= T:
        raise ValueError("num_passes must be an integer between 1 and T.")
    if causal and query_tokens != T:
        raise ValueError("causal=True requires full prefill (query_tokens=T).")
    if head_parallelism < 1 or merge_extensions < 0:
        raise ValueError("Invalid head_parallelism or merge_extensions.")
    if generate_tokens < 0:
        raise ValueError("generate_tokens must be nonnegative.")

    quotient, tail = divmod(T, num_passes)
    lengths = [quotient + (k < tail) for k in range(num_passes)]
    merge_rows = 2 ** merge_extensions
    partitions = head_parallelism * merge_rows
    sub_cols = array_cols
    if num_passes > 1:
        sub_cols = min(array_cols, math.ceil(lengths[0] / partitions))

    common = dict(
        H=H, d=d, array_rows=array_rows, array_cols=sub_cols,
        bytes_per_element=bytes_per_element,
        memory_bandwidth_bytes_per_cycle=memory_bandwidth_bytes_per_cycle,
        exp_latency_cycles=exp_latency_cycles, pe_mac_width=pe_mac_width,
        lower_mac_count=lower_mac_count, batch_size=batch_size,
        head_parallelism=head_parallelism, merge_extensions=merge_extensions,
        wavefront_fill=wavefront_fill,
    )
    aggregate = (
        "token_tiles", "total_merge_cycles", "vertical_fill_cycles_total",
        "dot_product_macs", "value_macs", "total_macs", "query_reads_bytes",
        "kv_load_bytes", "output_writes_bytes", "total_dram_bytes",
        "pipeline_fill_steps", "steady_state_steps", "flush_steps",
        "pipeline_fill_cycles", "steady_state_cycles", "flush_cycles",
        "compute_cycles", "memory_service_cycles", "pe_active_cycles",
    )
    result = {}
    compute, memory, cycles = [], [], []
    offset = 0
    carry_bytes = []
    for k, length in enumerate(lengths):
        active = T - offset if causal else query_tokens
        finished = length if causal else (query_tokens if k == num_passes - 1 else 0)
        current = simulate_2d_kv_stationary_array(
            **common, T=length, query_tokens=active, output_tokens=finished,
            generate_tokens=generate_tokens if num_passes == 1 else 0,
            debug_cycles=0,
        )
        if k == 0:
            result = current
        else:
            for field in aggregate:
                result[field] += current[field]
        compute.append(current["compute_cycles"])
        memory.append(current["memory_service_cycles"])
        cycles.append(current["total_cycles"])
        carry_bytes.append((active - finished) * H * batch_size * (d + 2) * bytes_per_element)
        offset += length

    reinject_cycles = 2 * exp_latency_cycles + math.ceil(6 * d / pe_mac_width)
    boundary = (num_passes - 1) * reinject_cycles
    total = sum(cycles) + boundary
    pe_count = array_rows * sub_cols
    physical_cols = partitions * sub_cols
    result.update({
        "T": T, "query_tokens": query_tokens, "num_passes": num_passes,
        "pass_lengths": lengths, "physical_cols": physical_cols,
        "sub_array_cols": sub_cols, "merge_rows": merge_rows,
        "reinject_cycles": reinject_cycles, "total_reinject_cycles": boundary,
        "total_cycles": total, "estimated_cycles": total,
        "total_cycles_multipass": total, "total_cycles_causal": total,
        "causal": causal, "pe_count": pe_count,
        # Shared logical KV slots, distinct from K replicated at individual PEs.
        "sram_bytes": 2 * physical_cols * d * bytes_per_element * min(
            batch_size, array_rows // (H * partitions)),
        "peak_carry_bytes": max(carry_bytes),
        "spill_read_write_bytes": 2 * sum(carry_bytes),
        "causal_cycles_per_pass": cycles,
        "causal_compute_per_pass": compute, "compute_cycles_per_pass": compute,
        "causal_memory_per_pass": memory, "memory_cycles_per_pass": memory,
        "causal_compute_total": sum(compute), "causal_memory_total": sum(memory),
        "pe_utilization": result["pe_active_cycles"] / (result["compute_cycles"] * pe_count),
        "arithmetic_intensity": result["total_macs"] / result["total_dram_bytes"],
        "query_throughput_q_per_cycle": H * batch_size * query_tokens / total,
    })
    if generate_tokens and num_passes > 1:
        # Fixed context. Later decode scans must reload all KV slices.
        decode = kv_stationary_metrics(**common, T=T, num_passes=num_passes, query_tokens=1)
        step_bytes = decode["total_dram_bytes"]
        gen_bytes = result["total_dram_bytes"] + generate_tokens * step_bytes
        result.update({
            "generate_tokens": generate_tokens, "kv_load_once_bytes": 0,
            "decode_dram_bytes_per_step": step_bytes,
            "decode_cycles_per_step": decode["total_cycles"],
            "total_generate_dram_bytes": gen_bytes,
            "total_generate_dram_mb": gen_bytes / (1024 ** 2),
            "total_generate_cycles": total + generate_tokens * decode["total_cycles"],
            "dram_per_token_kb": step_bytes / 1024,
        })
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate analytical 2D KV-stationary MQA performance with multi-pass re-use."
    )
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--array-rows", type=int, default=64)
    parser.add_argument("--array-cols", type=int, default=2048)
    parser.add_argument("--bytes-per-element", type=int, default=2)
    parser.add_argument("--memory-bandwidth-bytes-per-cycle", type=int, default=512)
    parser.add_argument("--exp-latency-cycles", type=int, default=4)
    parser.add_argument("--pe-mac-width", type=int, default=128)
    parser.add_argument("--lower-mac-count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--head-parallelism", type=int, default=1)
    parser.add_argument("--merge-extensions", type=int, default=0)
    parser.add_argument("--query-tokens", type=int, default=1)
    parser.add_argument("--causal", action="store_true",
                        help="Use the causal prefill schedule (query-tokens must equal seq-len).")
    parser.add_argument("--generate-tokens", type=int, default=0,
                        help="Project additional decode steps at a fixed context size.")
    parser.add_argument("--num-passes", type=int, default=1,
                        help="Number of re-use passes over T/P columns. Default 1 (no re-use).")
    parser.add_argument("--debug-cycles", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = kv_stationary_metrics(
        H=args.heads,
        T=args.seq_len,
        d=args.head_dim,
        array_rows=args.array_rows,
        array_cols=args.array_cols,
        bytes_per_element=args.bytes_per_element,
        memory_bandwidth_bytes_per_cycle=args.memory_bandwidth_bytes_per_cycle,
        exp_latency_cycles=args.exp_latency_cycles,
        pe_mac_width=args.pe_mac_width,
        lower_mac_count=args.lower_mac_count,
        batch_size=args.batch_size,
        head_parallelism=args.head_parallelism,
        merge_extensions=args.merge_extensions,
        query_tokens=args.query_tokens,
        num_passes=args.num_passes,
        causal=args.causal,
        generate_tokens=args.generate_tokens,
    )
    print(json.dumps({k: v for k, v in results.items() if k != "debug_trace"}, indent=2))


if __name__ == "__main__":
    main()
