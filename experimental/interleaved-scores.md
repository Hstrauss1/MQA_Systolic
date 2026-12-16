# Interleaving the lower score mesh

[`interleaved_scores.v`](rtl/interleaved_scores.v) instantiates `L` copies of
[`systolic_scores.v`](rtl/systolic_scores.v). Each copy handles one independent
128-beat dot product per head and column, with the same sequential FP32
accumulation order and final FP32 scale by `1/sqrt(128)`. This trades arithmetic
and input ports for throughput. All copies remain active during steady state.

## Launch and timing

The controller provides one valid bit per lane. Lane zero occupies the least
significant bits of each bus. On each valid beat, lane `l` accepts one FP16
element for each head at offsets `16*(l*H+h)` on `q_in` and each column at
`16*(l*C+c)` on `k_in`. The first accepted beat latches the 16-bit `q_index`
and `key_base` tags for that lane. The score for cell `j=h*C+c` carries the
query index and key index `key_base+c`. Reset discards partial work.

For `S=128/L`, launch query `i` in lane `i mod L` at `t=t0+i*S`. With no
bubbles a consumer samples its score at edge `t+130+h+c`. If a lane pauses,
count `3+h+c` edges from its last accepted beat. The output contains one
valid, one 32-bit score and two 16-bit tags per cell. The combinational
merge permits different lanes at different cells on the same edge. The
controller **must prevent two lanes from finishing the same cell on one
edge**. Simulation rejects this condition. The synthesized logic has no
arbitration, replay or ready signal. Gaps also require a check that the
downstream processor can accept the new spacing.

## Required source rates

Per clock at full utilization the lower mesh accepts `L*H` FP16 Q values
and `L*C` FP16 K values. Each K propagates down all heads. These are local
read rates, and cached K can be replayed. A shared resident tile with
regular phases can stripe dimension `d` across `L` banks per column using
`floor(d/S)` and address `d mod S`. At clock `t`, dimensions
`(t-t0-l*S) mod 128` occupy distinct banks. Independent pauses or a tile
change can invalidate this argument. The wrapper assumes external sources
and implements neither banking nor hazard avoidance.

| L | Launch spacing in clocks | Q bytes/clock, H=2 | K bytes/clock, C=2 | Scores checked |
|---:|---:|---:|---:|---:|
| 1 | 128 | 4 | 4 | 24 |
| 2 | 64 | 8 | 8 | 44 |
| 4 | 32 | 16 | 16 | 84 |
| 8 | 16 | 32 | 32 | 164 |
| 16 | 8 | 64 | 64 | 324 |

For H=32, C=196, L=16 the interface would require 1,024 Q bytes and
6,272 K bytes every clock. Sustaining that rate, fitting the replicated
resources, closing timing on the merge and draining scores into the upper
plane are separate system requirements.

## Reproduction

From the repository root with Icarus on PATH, run
`python -B experimental/rtl/check_interleaved_scores.py`. For the local
Windows distribution append `--windows-library ..\mqa-systolic-review\iverilog\Library`.

The native Icarus runs passed all 640 bitwise FP32 comparisons and checked
the tags, producing lanes and timing. Cases included reset during a stream,
FP16 subnormals, K reuse, a tile change, lane bubbles and different lanes
finishing different cells together. All four deliberate collision tests
with L greater than one failed as expected. Generic Yosys synthesis
(`synth -top interleaved_scores -noabc`, then `check -assert`) passed for
the default H=C=L=2. These tests cover the score plane alone.
