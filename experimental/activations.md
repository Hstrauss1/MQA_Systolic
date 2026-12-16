# SantaCoder causal attention on two real code inputs

I evaluated a [pinned SantaCoder checkpoint](https://huggingface.co/bigcode/gpt_bigcode-santacoder/tree/291931872cae83498cf984b16319f47f5e9e7a07) with 16 query heads, one shared KV head and head size 128. These are local CPU timings for attention and RTL simulations of selected rows. For the separate 32-head accelerator projections using production prompt lengths, see [the Azure replay](real-workloads.md).

## Measured attention wall time

Each number is a median in milliseconds over nine timed repetitions after one warmup per method. All three methods ran in shuffled order within each repetition. Projection, tokenization, the attention output projection, later layers and decoding were excluded. Ratios above 1 favor the KV-major pass. These are NumPy implementations on Windows ARM64. There is no GPU kernel or claim about production FlashAttention.

| File | Tokens | Dense ms | Query tiled ms | KV passes ms | Dense / KV | Query tiled / KV |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 128 | 3.14 | 4.02 | 4.06 | 0.773× | 0.989× |
| baseline | 512 | 38.72 | 29.06 | 29.69 | 1.304× | 0.979× |
| baseline | 1024 | 167.66 | 92.85 | 96.73 | 1.733× | 0.960× |
| baseline | 2048 | 662.91 | 328.79 | 337.79 | 1.963× | 0.973× |
| reuse | 128 | 2.61 | 4.00 | 3.99 | 0.654× | 1.002× |
| reuse | 512 | 40.13 | 33.70 | 31.08 | 1.291× | 1.084× |
| reuse | 1024 | 163.61 | 95.85 | 97.50 | 1.678× | 0.983× |
| reuse | 2048 | 677.12 | 335.97 | 338.94 | 1.998× | 0.991× |

At 2,048 tokens, the KV-major run was 1.96–2.00× faster than dense and 0.9–2.7% slower than query-major tiling by median time. The paired resampling intervals for query tiled / KV were 0.951–0.994× and 0.962–1.005×. The second interval includes parity. At 128 tokens both tiled implementations lose to dense. Two files do not establish how these results generalize.

[All observations](../results/activations/cpu_runs.csv) · [Medians and errors](../results/activations/cpu.csv) · [Paired intervals](../results/activations/paired.csv) · [Runtime](../results/activations/host.json)

The two prompts are prefixes of the **baseline_mqa_model.py** and **kv_reuse_model.py** files at Git commit `ddf5b185ef0e8e0470d1f9758e6e696cce0ac84d`. The original files tokenize to 2,664 and 3,544 tokens without special tokens. Each run uses a prefix within the native 2,048-position limit. The [source manifest](../results/activations/prompts.csv) hashes the code, tokens and projected tensors. The [weight manifest](../results/activations/inputs.json) pins the checkpoint and tensor hashes.

Using the [GPTBigCode layout](https://github.com/huggingface/transformers/blob/v4.35.2/src/transformers/models/gpt_bigcode/modeling_gpt_bigcode.py), I loaded only position and token embeddings, the first pre-attention layer normalization and the first QKV projection. Embedding addition, layer normalization and projection use FP32 math on FP16 checkpoint values. The projection splits into 2,048 query, 128 key and 128 value channels. Q, K and V are rounded to FP16, then promoted to FP32 for the CPU experiments. This implements the first layer's inputs and attention, without an end-to-end framework parity test.

* **Dense** processes one complete square score matrix per head with an explicit causal mask and stable softmax. It computes future dot products before masking.
* **Query tiled** keeps a 128-query tile resident and iterates over key tiles, skipping future tiles. It rescales a running maximum, denominator and numerator as each tile arrives.
* **KV passes** keeps a 128-key tile resident and iterates over eligible queries. All query states persist across passes. The two tiled methods batch all heads, use the same FP32 math and causal tile pairs, and differ in outer loop order and state residency. The CPU implementation uses tile-level NumPy operations, while the circuit performs individual key updates and a distinct 32-key merge.

The dense and tiled implementations have different blocking, memory use and Python overhead. The dense comparison includes the benefit of skipping future tiles. Query-major versus KV-major better isolates loop order. All outputs of the two tiled schedules matched bit for bit on these inputs. Dense and tiled outputs agreed within 5e−6 absolute plus 1e−5 relative tolerance. I checked 17 evenly spaced query rows per length including both ends, for all heads, against an independent shifted FP64 softmax. The largest sampled error was 9.98e−8.

The final batch ran after the other experiment jobs exited. The initial concurrent batch is retained separately in `cpu_concurrent*.csv`. The script requests one OpenBLAS, MKL and OpenMP thread before importing NumPy. The local threadpool inspector could not verify the native thread count. The 95% intervals resample nine paired iterations 10,000 times with a fixed seed. They describe repeat variability on this machine, not uncertainty over the population of inputs or models.

## Circuit replay

For each file and each of 512 and 2,048 keys, I selected the final query head with the largest sum of exponentials after subtracting its maximum logit. This stresses distributed probability mass without selecting by observed error. I replayed the same binary16 Q, K, V in serial and corrected Icarus simulations at four and eight lanes. Every raw state agreed with the corresponding FP32 model. The final division is performed in software. All 16 normalized outputs passed tolerance. Across 1,024 components per algorithm the largest errors were 3.49e−8 serial and 8.54e−9 corrected. The correction can also increase individual errors. The baseline 2,048-key eight-lane example changed from 7.80e−9 to 8.54e−9.

| Keys | Four-lane serial cycles | Four-lane corrected | Eight-lane serial | Eight-lane corrected |
|---:|---:|---:|---:|---:|
| 512 | 59,008 | 61,224 | 36,480 | 38,696 |
| 2,048 | 235,648 | 244,536 | 145,536 | 154,424 |

[Per-row head IDs, errors and clocks](../results/activations/rtl.csv) · [Cycle-by-cycle banked tests](../results/blockwise/memory.csv) · [Adversarial errors](blockwise.md)

I then drove the blockwise design and [its synchronous SRAM version](rtl/block_sram_pe.v) in lockstep on the same selected rows and synthetic edge cases. Each input update, merge word, handshake and valid output was compared. The 18 cases comprise 26 completed rows, 11,216 keys and no mismatches or added cycles. Stalled tests include a reset during a partial merge and randomized input and output backpressure. Two current-block banks at four lanes or four at eight provide the local beat. Two further banks pack adjacent merged numerators. Read and write phases alternate. A held read covers a write to the same single-port local memory. The [strict SRAM model](rtl/sram_model.sv) returns unknowns outside the read contract and the test rejects collisions.

## Reproduce

From the checkout with Git history, Python, NumPy, requests, tokenizers and Icarus available. The fetch step reads only required public data using byte ranges. No checkpoint code is imported. On normal Icarus installations omit the library flags. The packaged data excludes model weights, tokenizer and activation tensors.

```powershell
python -B analysis/fetch_santacoder.py
python -B analysis/benchmark_activations.py prepare
python -B analysis/benchmark_activations.py rtl --iverilog ../mqa-systolic-review/iverilog/Library
python -B experimental/rtl/check_block_memory.py --real --windows-library ../mqa-systolic-review/iverilog/Library
python -B analysis/benchmark_activations.py time --repeat 9
python -B analysis/summarize_activations.py
python -B analysis/check_system_study.py
```
