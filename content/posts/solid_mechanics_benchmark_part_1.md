---
date: '2026-12-15T09:00:00-05:00'
title: "Solid Mechanics Benchmark, Part 1: From My PhD Notes to 133 Questions"
description: "A derivation-heavy benchmark built from a 39-page LaTeX study guide, with a blind judge and no multiple-choice shortcuts."
series: "Solid Mechanics Benchmark"
part: 1
author: "Jorgen Bergstrom"
tags: ["LLM", "Benchmarking", "Mechanics", "llama.cpp"]
categories: ["Local LLM"]
bluesky: true
bluesky_image: /solid_mechanics_benchmark_part_1_cover.webp
images: ["/solid_mechanics_benchmark_part_1_cover.png"]
draft: false
---

## Introduction

As part of my preparation for my PhD qualifying exam at MIT (in Mechanical Engineering), I collected equations and derivations that I saved into a LaTeX [document](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/latex_source/JB_Equations.pdf).
I knew I would be tested on dynamics, thermodynamics, fluid dynamics, and mechanics of materials. The qualifying tests consisted of written and oral examinations over two days.
I remember how hard the exams were and how stressful it was since, as I recall, about 30% of the PhD students failed the qualifying tests.
It was quite a relief when the tests were over and I learned that I had passed!

Now, many years later, I thought that I could convert my study notes into an LLM benchmark.
There are, of course, already existing science benchmarks.
For example, the original MMLU (Massive Multitask Language Understanding) benchmark has 15,908 four-option questions across 57 subjects. The strongest models now exceed 90% on it, so it no longer separates them. MMLU-Pro (Wang et al., 2024) is the harder successor: 12,032 questions across 14 disciplines, mostly with ten options. It is still multiple choice.

These MMLU multiple-choice benchmarks are useful, but they reward recognition. My new mechanical engineering PhD qualifying exam benchmark is focused on something else: can the LLM produce the compatibility equations, derive the J-integral, and explain the stress field around a dislocation?

So I turned my qualifying study guide into a benchmark. This is **Part 1** of a three-part series. It covers what the benchmark is and how it is scored. [Part 2](/posts/solid_mechanics_benchmark_part_2/) covers the closed-book results, and [Part 3](/posts/solid_mechanics_benchmark_part_3/) covers what happens when the models are allowed to use the reference answers.

## Why another benchmark?

The short answer is that I wanted a benchmark where the answers look like the work I actually care about.

A typical multiple-choice benchmark can tell you whether a model recognizes the phrase "J-integral." It cannot tell you whether the model can write down the integral, explain the path independence, and avoid confusing the contour with the area integral. A model can score well on recognition and still fall apart when asked to derive something from a clean sheet of paper.

The benchmark is a narrow, deliberately difficult test of the material a solid mechanics PhD student is expected to know: definitions, formulas, derivations, statements, and concepts. The questions are self-contained, but they are not simplified. Many of them require several steps and a correct final equation.

There is also a practical reason. I have been running local models with `llama.cpp` on a single 16 GB GPU. I wanted a benchmark I could run end-to-end on that machine, with prompts and answers I could inspect, instead of a cloud leaderboard that hides the details. The whole pipeline - questions, prompts, raw answers, judge outputs, scripts - is in a public repository: [Jorgen-Bergstrom/Solid_Mechanics_Benchmark](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark).
I also wanted to know how good current local models are at advanced mechanical engineering theory.

## What is in it

The benchmark has **133 items** across **10 chapters**. The chapter distribution follows my source document, which is why it is uneven:

| Chapter | Items |
|---|---:|
| 1. Mathematical Foundation | 4 |
| 2. Tensor Algebra | 15 |
| 3. Dynamics | 8 |
| 4. Thermodynamics | 24 |
| 5. Fluid Mechanics | 10 |
| 6. Theoretical Elasticity | 24 |
| 7. Engineering Beam Theory | 2 |
| 8. Linear Elastic Fracture Mechanics | 9 |
| 9. Metallurgical Fundamentals | 27 |
| 10. Polymer Mechanics | 10 |
| **Total** | **133** |

The through-line is solid mechanics, but the qualifying exam also tested the supporting material a solid mechanics student is expected to know - mathematical foundations, tensor algebra, thermodynamics, fluid mechanics, dynamics, and metallurgy - so those chapters are included too.

The item types and approximate difficulty labels are also uneven:

| Type | Items | Difficulty | Items |
|---|---:|---|---:|
| Formula | 42 | Easy | 81 |
| Derivation | 37 | Medium | 46 |
| Definition | 32 | Hard | 6 |
| Concept | 20 | | |
| Statement | 2 | | |
| **Total** | **133** | **Total** | **133** |

The skew toward easy items is a property of the source and the way I labeled them. The hard set has only six items, so hard-item comparisons are noisy. I report them, but I do not rank models on six questions.

Each item is more than a heading and a one-line answer.

- a self-contained question;
- a reference answer extracted from the LaTeX source;
- the key points a complete answer must contain;
- common errors the judge should watch for;
- question-specific grading notes;
- the chapter, type, and difficulty labels.

The reference answers total about **72,000 characters**. The retrieval corpus built from those answers is about **26,000 tokens**. The source and the benchmark are frozen, with SHA-256 hashes in the repository, so the numbers in these posts refer to one fixed version.

## A sample question

Here is item 3.1, an easy derivation from the Dynamics chapter:

> Derive the equation for the harmonic vibrations of a spring in the presence of gravity. Also, what is the natural frequency and the time to complete one cycle?

That is a fair qualifying-exam question. A full-credit answer needs to:

- set up the force balance with gravity and the spring;
- identify the static equilibrium offset;
- derive the equation of motion about that equilibrium;
- give the natural frequency $\omega_n = \sqrt{k/m}$;
- give the period $T = 2\pi\sqrt{m/k}$;
- explain that gravity shifts the equilibrium but does not change the frequency.

A model can get partial credit for the equation but miss the period, or give the frequency but forget that gravity drops out of the oscillatory part. The rubric is designed to distinguish those cases.

## How it is graded

Free-form derivations do not have a single string to match, so exact-match accuracy is uninformative. I use a blind cloud-based LLM judge (DeepSeek V4.1 Flash, temperature 0) with the following 0-3 rubric.

| Score | Meaning |
|---:|---|
| 3 | Essentially complete and correct. |
| 2 | Correct approach, but incomplete or one minor error. |
| 1 | Major error, fragment, or only a small part addressed. |
| 0 | Wrong, irrelevant, a refusal, or no useful content. |

The judge sees the question, the reference answer, the key points, the common errors, the grading notes, and the candidate answer. It does **not** see the model name or the condition. That matters: the same judge scores every model, and a model cannot get a friendlier grade because of its name.

Validation was two-stage. The judge agreed with my hand scores on 17 of the 19 calibration controls, which were clear cases. I then ran a pre-registered blind audit: 38 answers stratified across score bands, scored by me before unblinding. My first pass agreed exactly on 20/38 (52.6%) and within one point on 35/38 (92.1%), with a mean bias of −0.39. The pre-registered agreement gates were not met (exact ≥ 80%, within-one ≥ 95%, |bias| ≤ 0.20). Almost all of the disagreement sat on the 2/3 boundary: I was scoring whether the answer was correct, the judge was scoring whether it covered the elements the key points and grading notes expect. After re-reading the 18 disagreements against the item-specific grading notes, I accepted the judge's score in every case, so no scores or results changed. There was no length reward (Spearman ρ = −0.23). Practically: the rubric is a coverage standard, not a correctness standard, and differences below about 0.1 are noise.

## What it measures, and what it does not

This benchmark measures whether a model can produce graduate solid mechanics and its supporting material from memory: definitions, formulas, derivations, and short conceptual explanations.
It is closed-book in the baseline condition, and the reference answers are from my PhD exam preparation document.

It is a small benchmark. 133 questions are enough to see large differences between a 0.5B model and a frontier cloud model. It is not enough to resolve every close comparison.

These limits are why I report paired comparisons and confidence intervals, not just a leaderboard. The question is not "which model is best at solid mechanics in general?" The question is "on this fixed set of 133 questions, with this judge, what changed?"

## What the first runs showed

I ran eight models: Qwen2.5-0.5B, gpt-oss-20b, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen4-35B-A3B, Inkling 2 Mini (26B-A1.8B), Qwen3 235B A22B (cloud), and Claude Haiku 5.5 (cloud). The full tables are in Parts 2 and 3. The short version:

| Condition | What happened |
|---|---|
| Closed book | Scores ranged from **0.34** for the 0.5B model to **2.57** (Claude Haiku 5.5, controlled), the best cloud score. The best local score is **2.52** (Qwen4-35B-A3B with thinking on), a statistical tie with Claude. Claude's native score is 2.55. |
| RAG top-5 | Retrieval helped every model; the best scores reached **2.90-2.95**. |
| Full context | It tied RAG for the strongest models, but cost about **28×** the prompt tokens and hurt the smaller ones. |

The smallest model is a scale check, not a recommendation. It scored 0.34 closed-book and 1.74 with RAG. Retrieval helped it a lot in relative terms and still left it far from useful. The interesting comparisons are among the 20B-35B local models and the cloud models.

## Reproducing it

The benchmark and the runs are in the public repository, [Jorgen-Bergstrom/Solid_Mechanics_Benchmark](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark), frozen and tagged as [`v1.0`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/tree/v1.0):

- [`data/benchmark_v1.jsonl`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/data/benchmark_v1.jsonl) - the 133 items.
- [`data/benchmark_v1_manifest.json`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/data/benchmark_v1_manifest.json) - counts, hashes, and curation files.
- [`data/source_manifest.json`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/data/source_manifest.json) - the frozen LaTeX source and compiled PDF hashes.
- [`data/runs/`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/tree/main/data/runs) - raw model answers.
- [`data/judge/`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/tree/main/data/judge) - judged answers and comparisons.
- [`scripts/run_condition.py`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/scripts/run_condition.py) - runs closed book, RAG, or full context.
- [`scripts/judge_answers.py`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/scripts/judge_answers.py) - blind judging.
- [`scripts/compare_conditions.py`](https://github.com/Jorgen-Bergstrom/Solid_Mechanics_Benchmark/blob/main/scripts/compare_conditions.py) - paired statistics.

The README has a copy-paste reproduction path, and the repository also carries the 133-item source document, the 19 calibration controls, and the 38-answer blind audit. Code is MIT; the benchmark data and the source document are CC BY 4.0.

The local runs used `llama.cpp` on an NVIDIA RTX 5060 Ti with 16 GB of VRAM. The cloud rows used OpenRouter.
The local marginal cost is electricity; the cloud closed-book rows cost about <span>$0.04</span>-<span>$0.08</span> each, and judging a 133-answer run costs about <span>$0.12</span>. The whole cloud experiment so far is under a dollar.
The point is not that these are the definitive numbers for all solid mechanics. The point is that the pipeline is small enough to inspect, rerun, and argue with.

## What's next

In [Part 2](/posts/solid_mechanics_benchmark_part_2/), I look at the closed-book results: which models know the material, where they fail, and whether thinking harder actually helps. In [Part 3](/posts/solid_mechanics_benchmark_part_3/), I give the models the source and compare retrieval with stuffing the whole document into the prompt.

