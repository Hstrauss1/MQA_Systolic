# One-row state handoff experiment

See the [connected floating-point implementation](../linked.md) for the subsequent numerical experiments. The tag-only check below remains a separate control test.

This RTL exercises one query head with a single live tuple on a fixed-width row. The source streams 32-bit token tags in increasing logical KV order. Each column holds one tag until its turn. A rotate and XOR update makes incorrect ordering observable. **Attention arithmetic, numerical precision, bandwidth, power and timing closure remain untested in RTL.** The 2,080- and 4,160-bit cases use the widths of 130 FP16 or FP32 fields as opaque payloads.

| Mode | Physical columns visited for 11 tokens on four columns |
|---|---|
| Direct, `ALTERNATE=0` | 0 1 2 3 → 0 1 2 3 → 0 1 2 |
| Alternating, `ALTERNATE=1` | 0 1 2 3 → 3 2 1 0 → 0 1 2 |

Direct mode returns the final column's tuple to column zero. Alternating mode retains the tuple at the endpoint and reverses both loading and traversal on the next pass. Reversing placement preserves logical token order, including a short last tile. With seven tokens the reverse tile visits 3, 2, 1 and stops. No arithmetic merge occurs between passes.

The synchronous controller accepts a job on `start_valid && start_ready`, then accepts tags on `kv_valid && kv_ready`. Each `trace_valid && trace_ready` commits one update. Hold `trace_ready` high for continuous stepping. The final output remains valid until accepted. A zero-length job returns the seed. Reset aborts the job. Set `COLUMNS >= 1` and `STATE_BITS >= 32`.

Both paths deliberately spend one cycle per boundary. For N positive tokens and C columns, the unstalled cycles from start acceptance to result availability are `2N + floor((N-1)/C)`. Loading and computation are serialized. The routing comparison needs synthesis and placement with the trace mux isolated, realistic KV loading, direction control, state arithmetic and matched I/O. A shorter physical feedback path could be offset by extra reverse links and multiplexers.

## Reproduce with Icarus

From the repository root, generate the Python predictions and run both testbenches. Fresh bytecode goes to a temporary directory.

```powershell
python -B analysis/experiment_decode.py
python -B experimental/rtl/check_icarus.py
```

The row scoreboard checks each logical tag, physical column, direction, post-update tuple, final held result and unstalled cycle count. It exercises lengths 0–65 with and without stalls for each direction mode at (columns, bits) = (1, 32), (4, 32), (5, 2080) and (16, 4160), plus reset during load and run. Expect 1,056 jobs and 16 aborts.

The separate SystemVerilog timing testbench tries a KV dispatch every cycle and rejects it if a future resource reservation would collide. The runner compares 144 schedules at T=65 and 72 at T=8192 against the Python CSVs, including 48 cases with a longer maximum feedback path. This checks the scheduling math under the same assumptions. It does not simulate a physical floating-point pipeline.

The Windows conda-forge Icarus 13.0 driver exited with 0xC0000005 after compilation, also on a trivial module. On that distribution, pass `--windows-library <path-to-Library>` to check_icarus.py to run ivlpp, ivl and vvp separately. All three stages completed successfully here. No HDL synthesis or physical routing was run.
