---
date: '2026-12-15T09:01:00-05:00'
title: "Solid Mechanics Benchmark, Part 2: How Much Do LLMs Actually Know?"
description: "Eight models, 133 derivation-heavy questions, no notes. The best local score now ties the best cloud score - but only when the model is allowed to think, at nine times the token cost."
series: "Solid Mechanics Benchmark"
part: 2
author: "Jorgen Bergstrom"
tags: ["LLM", "Benchmarking", "Reasoning", "Mechanics", "llama.cpp"]
categories: ["Local LLM"]
bluesky: true
bluesky_image: /solid_mechanics_benchmark_part_2_cover.webp
images: ["/solid_mechanics_benchmark_part_2_cover.png"]
draft: false
---

## Introduction

In [Part 1](/posts/solid_mechanics_benchmark_part_1/) of this series I turned my mechanical engineering qualifying-exam study guide into a 133-item LLM benchmark. This article summarizes the results from a closed-book (no source text, no retrieval, no hints) experiment using this benchmark.

I ran eight models:

- Qwen2.5-0.5B-Instruct, as a scale check
- gpt-oss-20b
- Qwen3.6-35B-A3B
- Qwen3.8-27B
- Qwen4-35B-A3B (35B-A3B MoE plus a 20.5B n-gram table)
- Inkling 2 Mini
- Qwen3 235B A22B, via OpenRouter
- Claude Haiku 5.5, via OpenRouter

> TL;DR: The results from the study show that a good local LLM knows a lot about solid mechanics!

The best local score is a tie with the cloud models tested. Qwen4-35B-A3B with thinking on scores **2.52/3**, against Claude Haiku 5.5 at **2.57**. The smallest model scored 0.34, which is not useful for this topic.

## Testing protocol

Most people do not turn the LLM thinking off. They use the model in its normal mode. But a benchmark needs a fixed protocol if you want to compare context conditions later.

For that reason I tested two closed-book numbers:

- **Controlled C0.** Thinking off for the Qwen models, reasoning low for gpt-oss-20b, reasoning off for Claude, and a strict single-pass run for Inkling. This is the apples-to-apples baseline used in Part 3.
- **Native C0.** Each model's normal/default thinking setting: Qwen thinking on, gpt-oss reasoning medium, Claude reasoning low, Inkling's hidden reasoning with the documented fallbacks. This is the "what do I get if I just use it?" number.

The **controlled** results show the lower bound for most models; Claude is the exception, scoring slightly higher with thinking off. The **native** table is the more realistic one.

Note that a thinking run needs enough output budget to finish, and the budget has to be read as part of the measurement. For example, the Qwen4 native row was run at a 32,768-token cap with a 24,576-token reasoning budget, and no answer was truncated.

## Results

| Model | Params / quant | Native C0 | Controlled C0 | Perfect (native) |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 0.5B dense, Q4_K_M | 0.34 | 0.34 | 2/133 |
| gpt-oss-20b | 21B total / 3.6B active, UD-Q4_K_XL | 2.07 | 1.96 | 57/133 |
| Qwen3.6-35B-A3B | 35B total / 3B active, UD-IQ3_S | 2.37 | 2.29 | 72/133 |
| Qwen3.8-27B | 27B dense, UD-IQ4_XS | 2.33 (2.54 completed) | 2.25 | 79/133 |
| **Qwen4-35B-A3B** | 35B total / 3.8B active + 20.5B n-gram table, UD-IQ4_XS | **2.52** | 2.35 | **90/133** |
| Inkling 2 Mini | 26.4B total / 5.4B active (1.8B per loop), UD-Q3_K_XL | 2.50 (final) | 2.48 (strict) | 85/133 |
| Qwen3 235B A22B (cloud) | 235B total / 22B active | 2.20 | 2.20 | 60/133 |
| Claude Haiku 5.5 (cloud) | cloud | 2.55 | 2.57 | 88/133 |

Values are mean rubric score out of 3. "Completed" for the 27B means the 122 answers that finished; the all-item mean counts the 11 non-terminations as zero. Inkling's controlled column is the strict single-pass run; the native column uses the documented 10.3 fallbacks. Claude's controlled run had 89/133 perfect answers, versus 88/133 native. Inkling is a looped MoE: the model name reports 1.8B active, while the effective active-parameter count used in the results is 5.4B. Qwen4 is not a 35B model on disk: the second file is a 20.5B per-layer n-gram embedding table that each token reads 16 rows from, which is why a "35B" model downloads 32 GB.

A few things stand out.

**Qwen4-35B-A3B and Claude Haiku 5.5 are equally good.**
Claude Haiku 5.5 still has the best single closed-book score, at 2.55 native and 2.57 controlled. Qwen4-35B-A3B with thinking on is at 2.52, and the paired difference is **−0.05** [−0.18, +0.08], p=0.54; which is a tie. Qwen4 scores 2.35 with thinking off, so thinking is worth **+0.165** [+0.07, +0.26] over its own one-shot run. Claude does not need that. Its reasoning-on run scored 2.55, marginally below its reasoning-off 2.57.

**A 235B model does not automatically beat a 35B local model.** Qwen3 235B scored 2.20, below the local 35B (2.37) and 27B (2.33), though those gaps are within the confidence intervals. That is not a knock on Qwen3 235B; it is a reminder that training mix and inference setup can matter more than parameter count alone. Parameter count is not destiny on a narrow exam.

**The 0.5B model is a scale check.** It scored 0.34, with 2 perfect answers out of 133. It is useful for showing what "too small" looks like. It is not useful for solid mechanics.

## What the scores mean

> A score of 3 is a complete, correct answer. A score of 2 is roughly "right approach, incomplete or one minor error." A score of 1 is a major error or fragment. A score of 0 is wrong, irrelevant, or empty.

So a score of 2.5/3 is not "85% correct" in the usual exam sense; it is 85% of the available rubric points. It means the average answer is between "correct but incomplete" and "complete." The best model is still losing points on derivations, symbol definitions, and edge cases. No model is close to a clean sweep.

The by-type breakdown makes the pattern clearer. This table uses each model's controlled run, plus two thinking-native columns (Qwen4 with thinking on, and Inkling's strict single-pass run) because those are the configurations that compete with Claude:

| Type | 35B | 27B | Qwen4 (off) | Qwen4 (think) | Claude | Inkling |
|---|---:|---:|---:|---:|---:|---:|
| Definition | 2.59 | 2.59 | 2.56 | 2.75 | 2.78 | 2.66 |
| Formula | 2.31 | 2.31 | 2.55 | 2.62 | 2.64 | 2.52 |
| Derivation | 2.19 | 2.05 | 2.16 | 2.46 | 2.43 | 2.41 |
| Concept | 1.90 | 1.85 | 1.90 | 2.00 | 2.30 | 2.20 |
| Statement | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 |

Definitions and formulas are the easy part. Derivations are harder. Concepts are harder still for the local models: the 35B, 27B, and Qwen4 one-shot all sit at 1.85-1.90 on concept questions, while Claude averages 2.30. The statement category has only two items, so the 3.00 is not meaningful as a ranking.

Qwen4's two columns are the most informative thing in that table. One-shot, it looks like the older 35B: a gain on formula (2.55 vs 2.31) and ties on derivation (2.16 vs 2.19) and concept (1.90 vs 1.90). That is what you would expect from a model that added a 20-billion-parameter n-gram lookup table (i.e. more recall). With thinking on, the formula gain disappears (+0.07) and derivation opens up (+0.30, to 2.46, the best local derivation score in the study). Deliberation buys the derivation; the lookup table buys the formula.

The difficulty breakdown, again on the controlled runs, tells the same story:

- Easy items: the 35B, 27B, Claude, and Inkling average about 2.6-2.8. Qwen4 is 2.69 one-shot and 2.75 with thinking.
- Medium items: about 1.75-2.3. Qwen4 is 1.89 one-shot and 2.28 with thinking.
- Hard items (selected models): Claude 2.00, Inkling 1.67, 27B 1.17, 35B 1.00, 235B 0.83, gpt-oss 0.67. Qwen4 is 1.33 one-shot and 1.17 with thinking.

There are only six hard items, so read that row as illustrative rather than a ranking. But the direction is clear: the hard items are where the rubric points disappear. A model that can recite a definition is not necessarily a model that can derive the result.

## Does thinking help?

This is the part I expected to be simple. It was not.

| Model | Baseline | Thinking (all) | Thinking (completed) | Δ all | Δ completed | Non-terminations |
|---|---:|---:|---:|---|---:|---:|
| **Qwen4-35B-A3B** | 2.35 | **2.52** | 2.52 | **+0.17 [+0.07, +0.26]** | +0.17 | 0 |
| Qwen3.6-35B-A3B | 2.29 | 2.37 | 2.37 | +0.07 [-0.04, +0.20] | +0.07 | 0 |
| Qwen3.6-35B-A3B (32k control) | 2.29 | 2.32 | 2.32 | +0.02 [-0.11, +0.16] | +0.02 | 0 |
| gpt-oss-20b | 1.96 | 2.07 | 2.07 | +0.11 [+0.00, +0.23] | +0.11 | 0 |
| Qwen3.8-27B | 2.25 | 2.33 | 2.54 | +0.08 [-0.07, +0.23] | +0.25 [+0.12, +0.37] | 11 |
| Claude Haiku 5.5 | 2.57 | 2.55 | 2.55 | -0.02 [-0.12, +0.08] | -0.02 | 0 |

All models, except the Qwen3.8-27B model, were able to provide answers to all questions. So the "Δ completed" column is only relevant for the 27B model.
The results for the 27B model is interesting. On the 122 items it finished, thinking-on is clearly better: the completed-only mean is 2.54, a paired gain of **+0.25** over the same items with a confidence interval that excludes zero. But it failed to finish **11 of 133** items. Each consumed 30,000-48,000 tokens of reasoning without producing a final answer; a larger 48k retry was started but stopped, so the 11 remain non-terminations. The failures are mostly medium-difficulty items, not just hard derivations: five derivations, four formulas, and two concepts. If you count those as zero, the all-item gain is **+0.08**, and the confidence interval includes zero. If you drop them, you are grading a different, easier benchmark.

The 35B and gpt-oss gains are small when activating thinking. The 35B's confidence interval includes zero; gpt-oss is borderline. Thinking changed some answers, but it did not change the overall picture.

Claude Haiku 5.5 is the opposite case. Reasoning-on changed 40 answers: 17 improved, 23 worsened, 93 stayed the same. The net difference is **−0.02**, with a confidence interval from −0.12 to +0.08. It reduced refusals from 26 to 17 and hallucination from 0.028 to 0.021, but it used about 26% more completion tokens and 21% more latency. Thinking made the model more willing to answer; it did not make it more correct.

Qwen4 is the exception, and it is the first local model in this study where deliberation produced a detectable gain: **+0.17**, with a confidence interval that excludes zero, 29 items improved and only 9 got worse. It is also the only row in which thinking paid off without costing coverage - nothing was truncated.

The practical takeaway is not "turn thinking off." It is that deliberation is a property of the model, not a switch you can count on. For four of the six rows here it moved the score by less than 0.12; for Qwen4 it moved it by 0.17, which is enough to change the conclusion of the study. It also changes the answer distribution, costs tokens and latency, and can prevent a model from finishing at all. If you are using a model interactively and it is not looping, leave thinking on. If you are building a benchmark or a batch pipeline, measure the coverage cost and the token cost, not just the mean score.

{{< admonition type=note title="Sidebar: when a thinking run is not actually thinking" >}}
A thinking run only counts if the model actually thinks. One subtle failure mode is a default chat-template flag. The server launcher used the Qwen setting `enable_thinking=false` by default; passing that flag alongside `--reasoning on` silently wins, so a run can claim to have thinking on while producing byte-identical answers to the reasoning-off baseline. If a reasoning switch appears to have no effect, check the server metadata before believing it.

Inkling 2 Mini makes the opposite point. Its hidden reasoning is built into the chat template, and the strict single-pass run failed to finish item 10.3 in closed book (reasoning loop, no final answer). The final closed-book score of 2.50 includes a targeted native-chat fallback for that one item; the strict single-pass score is 2.48. Coverage is part of the result, not a footnote.
{{< /admonition >}}

## Comparison between local and cloud models

The local models are free, and the cloud models tested here are very cheap.

| Model | C0 latency | API cost |
|---|---:|---:|
| Qwen2.5-0.5B | 1.6 s | - |
| gpt-oss-20b | 3.9 s | - |
| Qwen3.6-35B-A3B | 8.1 s | - |
| Qwen3.6-35B-A3B (thinking, 32k) | 36.1 s | - |
| Qwen4-35B-A3B (thinking off) | 6.7 s | - |
| Qwen4-35B-A3B (thinking on) | 61.4 s | - |
| Qwen3.8-27B | 33.2 s | - |
| Inkling 2 Mini | 114.2 s | - |
| Qwen3 235B A22B | 12.4 s | <span>$0.0382</span> |
| Claude Haiku 5.5 | 4.3 s | <span>$0.0611</span> (off) / <span>$0.0761</span> (on) |

Latency is from the closed-book runs on one RTX 5060 Ti; it is not a hardware benchmark. The 27B is about four times slower per answer than the 35B on this machine, which matters if you are running hundreds of questions. Inkling's hidden reasoning makes it the slowest local model by a wide margin.

Qwen4's two rows are the cost of the result. Thinking off, it is the fastest model in the study at 6.7 s per answer. Thinking on, it averages 61.4 s - a tenth of the speed - and consumed **839k** completion tokens across 133 questions, about nine times its one-shot run, for +0.17 of a rubric point. That is the trade you are making: the tie with Claude is real, and it costs 136 minutes of a 16 GB GPU against a few cents of cloud inference. Claude reaches its score either way.

The cloud closed-book rows cost about <span>$0.04</span>-<span>$0.08</span> each. Judging a 133-answer run costs about <span>$0.12</span>. The whole cloud experiment so far is under a dollar. That is one of the nice things about a 133-item benchmark: you can afford to be wrong and rerun.

## Caveats

This is a single run per model, not a repeated experiment. The judge is an LLM, calibrated at 17/19 exact on the calibration controls. A pre-registered blind audit of 38 answers was then scored by hand before unblinding: the first pass agreed exactly on 20/38 and within one point on 35/38, with a mean bias of -0.39. After re-reading the 18 disagreements against the item-specific grading notes, I accepted the judge's score in every case, so no scores changed. The rubric is a coverage standard, not a correctness standard. The benchmark has 133 items, only six of them hard, and it comes from my study guide. The models are quantized local builds and cloud endpoints that can change under the same name. Some of them may have seen similar material during training. The type breakdown is the partial answer to it: if the gain were memorization, it should show up on formulas and definitions, and instead it is concentrated on derivations.

The 0.5B's closed-book score includes 19 length-capped but non-empty answers. The 27B's native score includes 11 non-terminations, counted as zero. Those are not cosmetic details; they are part of what the models actually did.

Treat differences below about 0.1, and any gap whose confidence interval includes zero, as noise. The paired comparisons and confidence intervals in the results files are the safer signal.

## What's next

Closed book has a ceiling. Even the best model left about 15% of the rubric on the table, and the local models left more. The obvious next question is whether giving the model the source text fixes that.

In [Part 3](/posts/solid_mechanics_benchmark_part_3/), I compare three conditions: closed book, RAG (Retrieval-Augmented Generation) with the top five sections, and full context with all 133 sections. The short version: retrieval helped every model, full context was not an upper bound, and full context cost about 28× the prompt tokens of RAG. Qwen4 was not run in those conditions, so the open-book ceiling in Part 3 is still Inkling's 2.95.

Every answer and judge score behind these tables is in the [public repository](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark), tagged `v1.0`.
