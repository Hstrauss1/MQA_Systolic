# Registered two-dimensional MQA score mesh

The [lower mesh](rtl/systolic_scores.v) implements the stream directions in the [multi-head diagram](../documentation/resources/mqa-designs/MultiHeaded.png). Row h carries a query head east, and column c carries one shared key south. Every hop takes one registered clock. The scalar score leaves each cell for the corresponding upper vector unit.

## Interface and timing

Present one FP16 component for each of H queries and C keys on every valid input beat. Head or column zero occupies the least significant 16 bits. A vector is exactly 128 accepted beats in component order. The first beat captures q_index and key_base for all H heads. The key tag is key_base+c and must fit 16 bits. Inputs are aligned at the module boundary. Internal delays of h clocks at the west edge and c clocks at the north edge align the two operands at cell (h,c) after h+c clocks. A bubble propagates without advancing the component counter. Synchronous reset discards every partial sum and pending event.

Each cell computes a serial FP32 sum of FP16 products using [the existing operators](rtl/fp32_math.v). The product register and the accumulator each round independently. A separate multiply by FP32 0x3db504f3 applies 1/√128. The separate scaling path allows a new query to enter every 128 clocks without occupying the next query's multiplier slot. This implementation uses two multiplier instances and one adder per cell. It has one accumulator context per cell.

If the first accepted beat is at rising edge t and there are no input bubbles, the final product reaches cell (h,c) at edge t+127+h+c. The accumulator commits the sum one clock later. The scaled score and tags become valid after edge t+129+h+c, so a synchronous consumer samples them at **edge t+130+h+c**. With bubbles the consumer still samples exactly 3+h+c clocks after acceptance of the final component at the boundary. The two-head, four-column case therefore delivers this consumer schedule.

| Head | Column 0 | Column 1 | Column 2 | Column 3 |
|---|---:|---:|---:|---:|
| 0 | t+130 | t+131 | t+132 | t+133 |
| 1 | t+131 | t+132 | t+133 | t+134 |

The flattened event index is h×C+c. The corresponding score_valid bit qualifies the FP32 score and 16-bit score_q and score_k fields for one clock. Multiple cells can emit simultaneously. All columns emit, including masked positions. The consumer applies causal masking, checks the active column count, and must accept or buffer each valid event. There is no output backpressure. State feedback, V storage, key replay between queries, normalization and upper-unit scheduling are outside this module. In particular, the boundary source must replay the selected key vectors for each new query, with one K input stream per column shared across heads.

## Verification

The [testbench](rtl/tb_systolic_scores.sv) observes every incoming cell operand and both valid paths. Its [independent NumPy reference](rtl/check_systolic_scores.py) compares score bits, cell, query tag, key tag and exact output clock. Icarus passed 228 events over H×C shapes 1×1, 2×2, 2×4 and 3×2. Cases include consecutive queries, idle periods, gaps inside a vector, reset during a partial dot, reset before the completed dot exits the pipeline, cancellation, FP16 subnormals, a final-component impulse and masked key candidates. The first beat alone supplies the expected tags. The default 2×2 design also passed generic Yosys synthesis and structural checks. Neither simulation nor generic synthesis establishes a physical clock or the throughput of the upper attention path.

```powershell
python -B experimental/rtl/check_systolic_scores.py
yosys -p "read_verilog experimental/rtl/fp32_math.v experimental/rtl/systolic_scores.v; hierarchy -check -top systolic_scores; synth -top systolic_scores -noabc; check -assert; stat"
```

The Python command takes `--windows-library ..\mqa-systolic-review\iverilog\Library` for the local standalone Icarus installation.
