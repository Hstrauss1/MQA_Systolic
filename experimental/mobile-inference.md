# What would this change on a phone?

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

**The best first application is turning a growing message thread into a suggested action.** A user opens a conversation, asks what changed, and sees a proposed reply, reminder or calendar draft with the supporting message highlighted. The assistant can reuse the part of the conversation it has already read. The phone can keep private context local. The user sees the proposed action before anything is sent or changed.

The current project supplies a way to schedule causal attention. A practical phone needs a complete inference path and a competitive software baseline. The 580 mm² compute budget, 90–120 W system estimates, synthetic 45 nm memories and 32-head MQA geometry in the [large-array study](../CLUSTERED_ATTENTION.md) do not describe a mobile chip.

## Which experiences merit a hardware test?

| Interaction | Why it might benefit | Metric that could justify the work |
|---|---|---|
| Reply to the latest messages or extract commitments | The unchanged conversation may be long, while the useful answer is short | Joules per accepted suggestion, p95 time to first useful text |
| Ask follow-up questions about a downloaded document | Repeated queries can reuse a stable prefix offline | Time saved on the second and later turns at a fixed memory budget |
| Turn a transcript into tasks as a meeting progresses | New text usually appends to a stable history | Energy per accurate task, delay after the last utterance |
| Convert a voice instruction into a draft local action | Predict a short structured call with validated arguments | Exact action and argument accuracy, elapsed time from end of speech to preview |
| Fix a typo or suggest the next few words | Very short deadline and many interactions | Accepted corrections per joule against a tiny specialized keyboard model |

Speech recognition, search, OCR, app APIs and any irreversible action remain outside the attention unit. Each must be included when measuring the user experience. For actions, start with read-only retrieval and reversible drafts.

## What is already established?

- **Applications.** [Google ML Kit](https://developers.google.com/ml-kit/genai) already exposes on-device summarization, proofreading, rewriting and image description. [Google's Pixel 6 keyboard work](https://research.google/blog/grammar-correction-as-you-type-on-pixel-6/) reports under 22 ms for 60 characters with a 20 MB grammar model. A keyboard is an especially demanding baseline.
- **Small models and actions.** [MobileLLM, ICML 2024](https://arxiv.org/abs/2402.14905) studies sub-billion-parameter models with grouped-query attention. [FunctionGemma](https://huggingface.co/google/functiongemma-270m-it) targets structured function calls. Google's [Mobile Actions benchmark](https://ai.google.dev/gemma/docs/functiongemma/model_card?hl=ja) reports 0.30 s to first token and 125.9 generated tokens/s on an S25 Ultra CPU with four threads and dynamic INT8. Its task-specific fine-tuning improved accuracy from 58% to 85%. Those are vendor measurements on a particular workload.
- **Existing inference hardware.** [Apple](https://machinelearning.apple.com/research/introducing-apple-foundation-models) reported about 0.6 ms per prompt token and 30 generated tokens/s on iPhone 15 Pro with its 2024 on-device model. [llm.npu](https://arxiv.org/abs/2407.05858) studies prefill scheduling across smartphone processors. [SoulMate, ISSCC 2026](https://ssl.kaist.ac.kr/SoulMate/ISSCC2026_31.5_SoulMate.pdf#page=1) describes a fabricated 28 nm mobile SoC for personalized language processing. Comparing its reported chip power with this project's attention model would mix different measurement boundaries.
- **Reuse and decoding.** [Prompt Cache](https://arxiv.org/abs/2311.04934) describes reuse of recurring prompt components. The [Dynamic Flow, Static Graph preprint](https://arxiv.org/abs/2609.34727) explicitly addresses KV reuse on mobile NPUs. [Google's Gemini Nano deployment](https://research.google/blog/accelerating-gemini-nano-models-on-pixel-with-frozen-multi-token-prediction/) shares KV with a prediction head to reduce repeated generation passes. [HeteroInfer, SOSP 2025, Fig. 5](https://ipads.sjtu.edu.cn/zh/publications/sosp25-chen.pdf#page=5) shows why achievable bandwidth and processor contention matter for decoding.

These precedents rule out broad originality claims for a mobile inference chip, local summaries, grouped heads, cached prompts or speculative decoding. The part worth investigating is whether a small ordered attention engine can deliver more correct interactions per joule under measured changes to context, available bandwidth and power state than optimized reuse on an existing NPU.

## A new calculation for this project

We counted matrix multiply–accumulates (MACs) and bytes for two published configurations, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json). Both use two KV heads. Each serves seven or six query heads respectively. They require grouped operation and head dimensions 64 or 128. The current prototype has one shared KV group and dimension 128. These are synthetic interactions on paper. No phone executed these models in this experiment.

Let $L$ denote layers, $d$ the hidden dimension, $k$ the combined KV head dimension for one of K or V, $f$ the feedforward width and $V$ the vocabulary size. For $n$ input tokens with an exact, previously computed prefix of $p$ tokens, the counted work through the first output distribution is

$$
(n-p)L(2d^2+2dk+3df) + 2Ld[T(n)-T(p)] + dV, \qquad T(x)=x(x+1)/2.
$$

The middle term counts the two causal attention products. The other terms cover projections, gated feedforward matrices and one last-token vocabulary readout. Normalization, nonlinearities, embedding lookup, quantization, scheduling and memory latency are omitted. The warm case assumes an exact prefix that was already needed by a prior interaction. If building or keeping it is costly, charge that work to the session.

| 0.5B-shaped scenario | Prompt / reused tokens | Cold GMAC | Reused GMAC | Saved work | Prefix at INT8 KV |
|---|---:|---:|---:|---:|---:|
| Command | 64 / 48 | 23.13 | 5.90 | 74.49% | 0.281 MiB |
| Suggested reply | 256 / 192 | 93.15 | 23.65 | 74.61% | 1.125 MiB |
| Notification digest | 512 / 384 | 188.99 | 48.41 | 74.39% | 2.25 MiB |
| Conversation actions | 2,048 / 1,536 | 823.20 | 222.81 | 72.93% | 9 MiB |
| Document question | 4,096 / 3,072 | 1,826.66 | 524.41 | 71.29% | 18 MiB |

All five scenarios deliberately assume 75% reusable input. This is a sensitivity assumption, not an observed cache hit rate. Each INT8 token occupies 6 KiB across all layers on the smaller model and 14 KiB on the larger, before quantization metadata. A 1,536-token prefix for the larger model would take 21 MiB. FP16 doubles these footprints. Cache identity must cover the token sequence, positions, model version, adapters and user or app security boundary. Invalidate from the first changed token.

### How much could the alternating wave help?

On the 512-token example, causal QK and weighted-value products account for **2.99%** of counted MACs. If time were proportional to MACs, a 2% reduction in attention time would cut time to the first output by about **0.06%**. Actual attention can take a different share of time, particularly when bandwidth is scarce. Profile the device before deciding.

We also counted slots directly for an illustrative eight-column array. With 512 new rows, aligned dual broadcast needs 16,512 slots and alternating waves need 16,416. With an existing 384-token prefix and 128 new rows, those counts are 7,200 and 7,176. The schedule saves **0.58% cold and 0.33% warm** of arithmetic slots. The prefix reduces work for both designs. These numbers exclude I/O and use a smaller array than the Azure study.

For $m=n-p$ new tokens divisible by $2C$, each column processes $m/C$ rows. Adding the prefix extends each row by $p$ slots. The wave takes $[T(n)-T(p)]/C$ slots. Two groups of $C/2$ columns process aligned full blocks. In each set of four consecutive block endpoints, giving the outer two to one group and the middle two to the other balances the sums exactly. Dual takes $m/4-m/(2C)$ extra slots. The absolute gap is independent of $p$ for a fixed suffix, so its relative value shrinks as context grows.

### Why the memory system matters

Assuming four-bit matrix weights and one FP16 scale per 64 weights, the tied matrices occupy approximately 262 MB and 820 MB. If every generated token rereads them once and reads the 2,048-token INT8 KV history once, 30 tokens/s requires about **8.25 GB/s or 25.48 GB/s**, respectively. This is a traffic scenario with ideal within-group reuse. It excludes other apps, cache effects, extra activations and transfers. It is independent of the cold prompt MAC estimate.

[Count script](../analysis/mobile_budget.py) · [All 20 workload and precision rows](../results/cluster/mobile_budget.csv) · [Aligned block comparisons](../results/cluster/mobile_slots.csv). Run `python -B analysis/mobile_budget.py` to reproduce the tables.

## Minimum experiment before designing a chip

1. **Build a software baseline first.** Run the same small model and tokenizer on a phone CPU, GPU and NPU where supported. Include the platform's specialized features for that use case. Measure cold launches, warm repeats, edited histories and app switching.
2. **Isolate four effects.** Cross exact prefix reuse on/off with dual broadcast versus alternating waves. Hold output quality, model, precision, input tokens and clock limits constant. Include the energy to save, retrieve, invalidate and evict cached state.
3. **Prototype a small shared-memory unit.** Keep projections and feedforward layers on the NPU. Add a tiled KV reader with broadcast within each group, ordered local accumulation, indexed output and clock gating. Sweep 0.5–4 MiB of local buffering with larger context in shared memory. Test whether reusing the existing NPU is cheaper after interface overhead.
4. **Measure the user outcome.** Record first useful text, time to preview the correct action, missed deadlines, energy per successful task, peak memory, sustained temperature and concurrent app load. Reject an accelerator that wins only on the attention microbenchmark.

A defensible mobile contribution would be a repeatable measured advantage on those interactions with a fair cache-enabled baseline. The present evidence supports a prototype and a test plan.
