---
date: '2026-12-15T09:02:00-05:00'
title: "Solid Mechanics Benchmark, Part 3: Does RAG Beat the Whole Textbook?"
description: "Retrieval helped every model. Full context tied the strongest models, hurt the smaller ones, and cost about 28x the prompt tokens."
series: "Solid Mechanics Benchmark"
part: 3
author: 'Jorgen Bergstrom'
tags: ['LLM', 'RAG', 'Benchmarking', 'llama.cpp']
categories: ['Local LLM']
bluesky: true
bluesky_image: /solid_mechanics_benchmark_part_3_cover.webp
draft: false
---

## Introduction

In [Part 2](/posts/solid_mechanics_benchmark_part_2/) of this series I showed that the best closed-book score (on the new [solid mechanics benchmark](/posts/solid_mechanics_benchmark_part_1/)) was 2.55 native / 2.57 controlled for the cloud reference, and a local model has tied it at 2.52. That is a good result, but it also means the best model still left about 15% of the rubric on the table with no notes. The obvious next question is whether giving the model the source fixes that.

There are two common ways to do it:

1. **RAG** (Retrieval-Augmented Generation). Split the source into sections, embed them, retrieve the top five at query time, and put only those sections in the prompt.
2. **Full context.** Put the entire source in the prompt and let the model find what it needs.

The intuition is that full context should be an upper bound. It contains everything RAG could possibly retrieve. What could go wrong?

Quite a lot, it turns out. Retrieval helped every model. Full context tied RAG for the strongest models, hurt the 20B model, and gutted the 0.5B model, all while sending about **28×** more prompt tokens. The intuition is wrong because the model is part of the system: having the text in the prompt is not the same as being able to use it.

## The setup

The corpus is the benchmark's own 133 reference-answer sections. One section per chunk. The chunk text is a neutral section label plus the reference answer; the benchmark question, title, and rubric fields are excluded. The whole corpus is about **26,000 tokens**.

The retriever is deliberately simple:

- **Embedding:** `all-MiniLM-L6-v2`, 384 dimensions, L2-normalized.
- **Index:** FAISS `IndexFlatIP`, exact cosine search over 133 vectors.
- **Top-k:** 5.
- **Chunking:** one section per chunk, not fixed token windows. The source is equation-heavy; cutting every 512 tokens would slice formulas in half.

I validated retrieval before generating any answers: the gold section was in the top five for all 133 questions and ranked first for 86.5% of them (Recall@5 1.000, MRR 0.918). So the results below are not retrieval misses.

The prompt is the same across conditions except for the context block. Same system prompt, same sampling, same judge. I use the **controlled** closed-book baseline here - thinking off for the Qwen models, reasoning low for gpt-oss, reasoning off for Claude - so the only change is the context. Inkling 2 Mini uses its final documented 10.3 fallbacks; its strict single-pass numbers are 2.48 / 2.92 / 2.95. The native-thinking numbers are in Part 2.

The RAG prompt is about **990 tokens**. The full-context prompt is about **27,700 tokens**, including instructions and the question. That is the whole book, every time.

## RAG helped every model that was run

The following table shows the results:

| Model | C0 closed book | C1 RAG top-5 | C2 full context | C1 − C0 | C2 − C1 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0.34 | 1.74 | 0.81 | **+1.41** | **−0.94** |
| gpt-oss-20b | 1.96 | 2.71 | 2.47 | **+0.75** | **−0.24** |
| Qwen3.6-35B-A3B | 2.29 | 2.82 | 2.83 | **+0.53** | +0.01 |
| Qwen3.8-27B | 2.25 | **2.90** | not run | **+0.65** | - |
| Inkling 2 Mini | 2.50 | **2.95** | **2.95** | **+0.45** | 0.00 |
| Qwen4-35B-A3B | 2.35 (2.52 with thinking) | not run | not run | - | - |

Values are mean rubric score out of 3. The RAG gains are all positive, and their 95% confidence intervals exclude zero. The full-context losses for the 0.5B and gpt-oss are also clear; the 35B and Inkling differences are statistically indistinguishable from zero. Inkling's row uses its final fallback-adjusted scores throughout; its strict single-pass scores are 2.48 / 2.92 / 2.95, and the paired deltas here use the final scores.

Qwen4 is in the table for completeness, not for comparison: I ran it closed-book only. Its controlled closed-book score (2.35) fits this column, and the table's premise is that the same model is run in all three conditions. Read its row as "the strongest closed-book model in this study has no open-book number yet," not as a zero gain.

RAG also raised the number of perfect answers:

| Model | C0 perfect | C1 perfect | C2 perfect |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 2/133 | 39/133 | 9/133 |
| gpt-oss-20b | 50/133 | 97/133 | 80/133 |
| Qwen3.6-35B-A3B | 65/133 | 110/133 | 113/133 |
| Qwen3.8-27B | 64/133 | 120/133 | - |
| Inkling 2 Mini | 85/133 | 126/133 | 126/133 |

The pattern is consistent: retrieval is the single biggest improvement in the study. The 0.5B model gains the most in absolute points, which sounds impressive until you notice it is still at 1.74. Retrieval gives a small model the text; it does not give it the ability to use the text well.

The strongest local results are the 27B at 2.90 and Inkling at 2.95. The 35B is at 2.82. gpt-oss is at 2.71. Those are large jumps from closed book, and they are the reason RAG is the default recommendation.

## Full context is not an upper bound

This is the result I did not expect.

For the 35B, full context is a wash: 2.83 versus 2.82 for RAG, a difference of +0.01 with a confidence interval that includes zero. For Inkling, it is exactly tied: 2.95 versus 2.95. If you have a strong long-context model and the corpus fits, full context can match retrieval.

For the smaller models, it is worse:

- **gpt-oss-20b:** 2.47 with full context versus 2.71 with RAG, a loss of **−0.24**.
- **Qwen2.5-0.5B:** 0.81 with full context versus 1.74 with RAG, a loss of **−0.94**.

The 0.5B run did fit. The prompt is about 27,700 tokens, and the model has a 32k context window. It ran, produced answers, and scored worse. The problem is not that the book was missing. The problem is that the model could not use it.

Why does this happen? A few reasons, all visible in the data:

**More context is more distraction.** A 27.7k-token prompt gives the model 133 sections to choose from. A strong model can select the relevant one; a weaker model gets lost. The 0.5B's full-context answers often hit the output cap, and its score collapsed. The gpt-oss model also lost ground, even though it is much more capable.

**Long-context handling is a separate skill.** A model can have a large context window and still be bad at using the middle of a long prompt. The benchmark measures the whole system: retrieval plus prompt plus model plus output budget. Full context removes the retrieval error but adds a much harder selection problem.

**The cost is not just tokens.** Full context sends about **28×** the prompt tokens of RAG: 27,700 versus 990. On a local GPU, that is prefill time and KV-cache memory. On an API, that is money on every query. The 35B and Inkling do not gain accuracy from it; the smaller models lose accuracy. Paying 28× for the same or worse result is a bad trade.

## The Inkling 10.3 story

Inkling 2 Mini is the strongest local model in the RAG condition, but it needed one fallback to get there.

Item 10.3 - the Cauchy stress for the Arruda-Boyce eight-chain model in the Gaussian-chain limit - did not finish with the standard RAG top-5 prompt. A top-10 retrieval with a 48k native-chat fallback produced the full answer, scored 3/3. The final RAG score is 2.95 with 133/133 coverage; the strict single-pass RAG score is 2.92.

That is a small detail in the aggregate, but it is a useful one. Retrieval can put the right section in front of the model and the model can still fail to finish. Coverage is part of the result, not a footnote.

## Cost and latency

The prompt-token difference is the headline:

| Condition | Prompt tokens per question |
|---|---:|
| Closed book | ~95 |
| RAG top-5 | ~990 |
| Full context | ~27,700 |

At Claude Haiku 5.5's list price of about **$0.10 per million input tokens**, 1,000 questions would cost roughly **$0.10** with RAG and **$2.77** with full context, before output tokens. The cloud full-context run was not part of this study; that calculation is an illustration of the token ratio, not a measured bill.

Local latency is more subtle. On this machine, RAG was often *faster* than closed book because the grounded answers were shorter:

| Model | C0 latency | RAG latency | Full-context latency |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 1.6 s | 1.9 s | 5.3 s |
| gpt-oss-20b | 3.9 s | 3.5 s | 4.9 s |
| Qwen3.6-35B-A3B | 8.1 s | 4.1 s | 4.0 s |
| Qwen3.8-27B | 33.2 s | 16.3 s | not run |
| Inkling 2 Mini | 114.2 s | 44.7 s | 52.1 s |

Those numbers are from one RTX 5060 Ti, so do not treat them as a hardware ranking. The point is that prompt tokens are not the only cost: output length, prefill, and the model's willingness to stop all matter. A 28× prompt can still be faster if it produces a shorter answer. On an API, the prompt tokens are the bill.

## What I would do

1. **Measure recall before you trust the answer scores.** If you cannot show the gold section reaching the top-k, you do not know whether a low score is a retrieval failure or a model failure. The retrieval metrics for this corpus are in [`data/retrieval/`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/tree/main/data/retrieval), including a no-label ablation.
2. **Do not assume full context is better.** Test it on your model. For the 35B and Inkling it ties RAG; for gpt-oss and the 0.5B it is worse.
3. **Use retrieval for small models.** Full context is not a shortcut around model capability. The 0.5B is the clearest example: giving it the whole book made it worse.
4. **Use full context only when the model is strong and the corpus fits.** Even then, compare the accuracy gain with the 28× token cost. A tie is not a win if you are paying 28×.
5. **Budget for non-termination and truncation.** The 0.5B's full-context run includes 44 length-capped answers; Inkling needed a fallback for 10.3. A benchmark that silently drops those answers is measuring a different system. And when a model does produce a long reasoning trace, check that the reasoning switch actually took effect - see the sidebar in Part 2, where a default chat-template flag silently cancelled a thinking run.

## Caveats

This is a controlled retrieval test, not a production RAG system. The corpus is the benchmark's own 133 reference-answer sections, so the gold section is always in the index: it measures whether a model can use a relevant section once it is retrieved, not whether a retriever can find that section in a messy collection of papers, slides, and tables. The per-section topic label is a derived descriptor, not the question or the answer, but it does make this corpus easier than a real one. A real collection with tables, figures, and near-duplicate sections would be harder.

The study is also incomplete in three places: the 27B full-context cell was not run, Qwen4 was not run in RAG or full context, and the cloud models were not run in RAG or full context. The 27B dense full-context run is slow and expensive on this machine; the Qwen4 open-book cells postdate this round; the cloud context runs were outside the budget. The table says "not run" rather than pretending otherwise.

The rest of the caveats are the same as Part 2: 133 items, one source, one retriever, one run per condition, an LLM judge, and a completed blind audit of 38 answers. The paired comparisons are the safer signal; differences below about 0.1 are not.

## The takeaway

Retrieval is the better default. It helped every model it was run on, it costs about 1/28th of full context in prompt tokens, and it does not require the model to be good at long-context selection.

Full context is not an upper bound. It is a different task: the model has to find the relevant section in a much larger prompt. Strong models can do it; weaker models cannot. If you are choosing between the two, measure both. If you are choosing a default, retrieve.

The benchmark, prompts, raw answers, and judged outputs are in the [public repository](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark), tagged `v1.0`. If you want to argue with the numbers, the place to start is [`data/results/benchmark_v1_results.md`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/data/results/benchmark_v1_results.md) and [`data/retrieval/benchmark_v1_topics_retrieval.md`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/data/retrieval/benchmark_v1_topics_retrieval.md).
