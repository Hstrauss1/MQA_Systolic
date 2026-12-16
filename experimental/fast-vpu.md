# Streaming upper vector unit

`rtl/fast_vpu.v` implements the upper online-softmax update for one head and one scaled FP32 score per launch. It accepts 128-element numerator vectors in FP32 and matching stationary value vectors in FP16. The caller supplies the prior maximum and denominator alongside each score. A first-key launch ignores the incoming state. The final division by the denominator belongs to the consumer.

## Fixed timing

Let B = 128 / LANES. Supported lane counts are 4, 8 and 16. Transfer times denote rising edges. Synchronous reset discards all outstanding work.

| Edge relative to an accepted start | Operation |
|---|---|
| t | Sample first, score, m_in and l_in when start_valid and start_ready are high |
| t + B | Earliest next scalar launch |
| t + 9 | meta_valid marks updated m_out and l_out on the first vector input beat |
| t + 9 through t + 8 + B | uv_ready samples u_in and v on every edge |
| t + 12 through t + 11 + B | u_valid presents the updated u_out beats in the same order |

There is no vector input valid signal and no downstream ready signal. A launch reserves all B input and output transfers. The producer must have the data available throughout that window. The sink must always accept each valid beat. The source can leave gaps between launches. On continuous launches the vector-valid signals remain high across boundaries. Count B beats or use meta_valid to identify boundaries. The lowest bits carry lane 0.

At 16 lanes, the next scalar may arrive one edge before the prior metadata and first vector input are transferred. Keep distinct state contexts for independent queries. A dependent update of the same query must wait for its previous M, L and U to be available at the required inputs. Reaching the block's initiation interval requires sufficient independent work and memory bandwidth.

## Arithmetic and alignment

Write S for the supplied scaled score, M for the old maximum and M′ for max(M, S). For finite inputs one of the rescaling factors exp(M − M′) and exp(S − M′) is exactly one. The hardware computes one nonpositive difference and one exponential. It multiplies either the old numerator or V by the non-unit factor, rounds that product to FP32, and adds the remaining operand. A first key forces zero old state, a zero old coefficient and unit value coefficient. The denominator uses the same update with a new contribution of one.

Each vector lane contains a multiplier and a separate adder. The scalar path has its own difference adder, five-register exponential, denominator multiplier and denominator adder. At t + 8 the previous metadata and scale are captured even if a new scalar launches on that edge. Registers carry the selected vector coefficient and unit addend alongside their corresponding data. This prevents a new maximum in an adjacent context from rescaling the wrong vector.

The primitive arithmetic uses round-to-nearest-even with signed-zero handling for subnormal FP32 inputs and flushed subnormal results. The unit-coefficient bypass preserves that convention because the adder also treats subnormal inputs as signed zero. The exponential uses the same approximate range reduction and polynomial as `score_vpu.v`. Bitwise equivalence here refers to that arithmetic convention. Test inputs are finite.

## Checks and measured clocks

From the repository root run the following with NumPy and Icarus. For the portable Windows package append `--windows-library ../mqa-systolic-review/iverilog/Library`.

```powershell
python -B experimental/rtl/check_fast_vpu.py
```

The checker compiles the fast and original serialized units separately with the same 67 score fixtures. Each simulation compares the two scalar and 128 vector results per transaction bitwise to independent software targets. The fast bench checks every handshake edge, reset during live work, minimum launch spacing and gapped launches. First-key priors are driven unknown. Cases include equal and changing maxima, underflow, signed zeros, FP16 and FP32 subnormals, and exact cancellation. The regular numerical fixtures have a maximum normalized absolute error of 7.49×10⁻⁷ against a separate FP64 weighted sum. Additional bit-pattern cases check the primitive-specific signed-zero and flush behavior.

| Lanes | Minimum launch interval | 67 continuous launches | 67 gapped launches | 67 serialized launches without stalls |
|---:|---:|---:|---:|---:|
| 4 | 32 | 2,156 | 2,696 | 5,226 |
| 8 | 16 | 1,084 | 1,624 | 3,082 |
| 16 | 8 | 548 | 1,088 | 2,010 |

All 402 fast transactions passed, with the original serialized unit also passing the same targets. Fast timing spans first accepted score through final output, inclusive, giving 67B + 12 clocks for a continuous run. Serialized timing includes its final metadata handshake. These are standalone unit simulations. No lower dot-product mesh, storage conflicts, score transport, clock-frequency change or system-level gain is included.
