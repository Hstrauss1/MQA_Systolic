# Scaling the two-column wave by replaying causal prefixes

The fixed-resource schedule comparison is **overlap versus barrier at the
same L and W**. At 16 resident rows and L=W=16, overlap takes 404.1 billion
projected clocks versus 657.3 billion with a drain between passes, a 38.5%
reduction. With an entire prompt resident, the reduction falls to 1.2%.
The tradeoff is traffic. The small design refills 94.05 KV rows per original
token on average. The underlying arithmetic and memory costs matter more
than the turn policy when suffixes are long.

## Basis of comparison

The [trace frequencies](../results/real/lengths.csv) cover 8,819 Azure code
and 19,366 conversation prompts, 40,421,844 tokens total. Only prompt lengths
enter the projection. All totals sum clocks weighted by request counts. Each
request runs separately with two heads, two columns, 128 FP16 components and
FP32 state. Clocks start after the command handshake and end at the last
accepted state word. No final division, host work or downstream layer is
included. Every ready/valid interface can sustain its peak rate.

The comparison baseline is [cached_array](rtl/cached_array.v) W=F=4,
which loads the full KV once, keeps two queries in its PEs and supports odd
lengths. For `p=ceil(n/2)` it takes `97*n+p+115*p*(n-p+1)` clocks.
The full trace projects to 3,484,179,807,984 clocks. The [control runs](../results/stationary/wave_control.csv)
measure 3,080 and 9,840 clocks unstalled for N=8 and 16, respectively.
See [check_wave_control.py](rtl/check_wave_control.py) for both FP32
reduction orders, the FP64 reference and deliberate backpressure.

### Projected cached clocks divided by overlapped wave clocks

| Resident rows per store | KV rows per input token | L1 W4 | L2 W4 | L4 W4 | L8 W8 | L16 W16 |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 94.054 | 0.868 | 1.667 | 3.084 | 5.396 | 8.622 |
| 64 | 23.892 | 0.891 | 1.766 | 3.468 | 6.695 | 12.517 |
| 256 | 6.362 | 0.897 | 1.788 | 3.556 | 7.033 | 13.756 |
| Entire prompt | 1.00035 | 0.898 | 1.795 | 3.582 | 7.135 | 14.156 |

The serial wave loses to the cached control. Increasing L replicates the
lower score mesh, and raising W widens the upper vector units and internal
banks. Ratios assume common clock periods despite different hardware.
They do not establish speedups under equal area or power. The native control
is granted full KV capacity even when the wave is constrained. For the
64-row L16 W16 case, the ratios are 12.554 on code and 12.463 on conversation.

### Projected barrier clocks divided by overlapped clocks, same hardware

| Resident rows per store | L4 W4 | L8 W8 | L16 W16 | L16 W16 I/O share, overlapped |
|---|---:|---:|---:|---:|
| 16 | 1.225 | 1.393 | 1.627 | 30.8% |
| 64 | 1.071 | 1.137 | 1.256 | 12.0% |
| 256 | 1.020 | 1.039 | 1.077 | 4.3% |
| Entire prompt | 1.003 | 1.006 | 1.012 | 1.6% |

## Timing and storage assumptions

Odd lengths append one dummy query and KV, costing 14,208 additional tokens.
The later dummy cannot affect a real causal output. Set `m` to the padded
length, `S=128/L` to the launch spacing and
`T=131+(H-1)+21+128/W` to the time through the last committed vector.
There are `m*(m+2)/4` query visits over all KV pairs. A contiguous page with
`v` visits costs `(v-1)*S+T` plus turn bubbles. A barrier adds `T-S` at each
internal pass turn. Overlap instead adds `max(0,128-r*S)` where `r` queries
repeat on the next pass. This releases a query's SRAM port after 128
consecutive serial reads. The previous carry has also been committed in time.

For a fixed limit G, partition the prompt from the **end** in groups of G
rows so the first group can be short. Keep one group's Q and state resident,
loading a single page of KV at a time. Group j streams KV pages 1 through j.
Each earlier page visits every query in the group for each key pair. The
diagonal page visits progressively shorter suffixes. Every page drains
before the next page fills, with no overlap credit for transfers. For
instance N=38 and G=16 yields groups 6,16,16 and KV fills of 6,22,38 rows.
An earlier page sees G repeated queries, so G at least L avoids bubbles
on these rectangular portions. Even boundaries preserve KV parity.

Each KV row costs 32 clocks at 16 bytes/clock. Every query loads once for
32 clocks at 16 bytes/clock, then emits one metadata beat and 32 FP32
vector beats across both heads. Logical resident bytes are
`G*(512 KV+512 Q+1040 state)`, giving 33,024, 132,096 and 528,384 bytes.
This excludes SRAM rounding, ports, delay lines and control. The largest
14,050-token request would require 28,999,200 logical bytes for ideal
residency. The 16-row schedule transfers 2.009 TB of logical payload over
the trace, versus 83.46 GB for ideal residency. This is interface traffic.
Whether refills hit another cache or DRAM is unspecified.

The optional `cached_same_pages` column grants the cached control the same
Q and KV paging pattern as the wave. It charges the same I/O, one prime
per query pair per page and 115 clocks per visit, allowing free intermediate
state restoration and eviction. This is an optimistic cost for that specific
extension. The headline comparator uses the native cached schedule.

The summary also gives an optional `qstream_cycles` projection. Load KV,
then start the first pass after just one full Q. The remaining arrivals
are 32 clocks apart, saving `min(32,S)` per additional query within each
group. Page fills and output drains stay serialized. For G=16 and L=W=16
this changes the projected pooled ratio from 8.622 to 8.628. Overlapping
the first Q loads has little effect on the full trace.

## What has been checked

[wave_array.v](rtl/wave_array.v) implements a fixed-length whole command.
The projection extends it to arbitrary lengths and explicit paging.
Implementing paging requires global tags with local row addressing, seeding
the K delay line on the first **active** query in each pass, restoring
earlier state when a page starts at a nonzero global key, and draining
before pages reuse SRAM. Bank sizes above the current 8, 16 or 32 rows
require new RTL. The model charges no page-management delays beyond the
stated drains and fills. Timing closure, SRAM scalability, memory contention
and a paging controller remain unverified.

Run `python -B analysis/wave_scale.py` then
`python -B analysis/check_wave_scale.py` from the repository root.
The second command checks the equations by scheduling every launch for
1,840 combinations, checking same-query release, lane reuse, consecutive
K forwarding, carry timing, parity and causal coverage. It reconstructs the
weighted totals and verifies all 40 cached RTL runs including waits.
Four direct native Icarus runs of H2 with random data and no stalls
matched exactly. L=W=16 with overlap took 1,377 and 2,729 clocks at N=8
and N=16. L=W=4 took 2,028 with a barrier at N=8 and 4,073 with overlap
at N=16. The tests check these anchors and additionally read any available
`wave_array*.csv` and `wave_qstream*.csv` captures.

[Summary](../results/stationary/scale.csv) and
[per-length results](../results/stationary/scale_lengths.csv) use cap zero
for the full-residency projection. All large-geometry values are modeled.
