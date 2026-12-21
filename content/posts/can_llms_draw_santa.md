---
date: '2026-12-21T10:45:00-05:00'
draft: false
title: 'Can LLMs Draw Santa? A Very Informal SVG Benchmark'
author: 'Jorgen Bergstrom'
description: "Twelve models, one Christmas prompt, and a pile of SVG: where LLM-generated vector art succeeds, where it breaks, and why the reindeer are the real test."
tags: ['LLM', 'SVG', 'llama.cpp', 'Christmas']
categories: ['Local LLM']
---

With Christmas almost here, I did a small seasonal experiment: can language
models draw Santa Claus flying across the night sky with his reindeer — not as
a pixel image, but as hand-written SVG from a text prompt?

SVG is an interesting target for this. It is plain text, easy to validate, and
easy to render, so I could ask both small local models running under
`llama-server` and larger hosted models the same question and compare the
results directly. Twelve models produced something. Two produced scenes that
genuinely surprised me, and a couple of the most polished-looking results got
the basic geometry wrong.

## The prompt

Every model got the same request sentence, typo included:

> I am interested in exploring how good different LLMs are at creating SVG
> images from a text prompt. As a first example, can you create an image of
> Santa Clause flying in the sky with his raindeers. Make the background a nice
> winter theme.

Each SVG was checked for well-formed XML and rendered with `rsvg-convert`. All
twelve SVG files are syntactically valid. None of the failures below are
parse errors or missing brackets — they are failures of drawing.

## The gallery

### Local models (llama.cpp)

#### gpt-oss-20b

<img src="/santa/gpt-oss-20b.webp" alt="gpt-oss-20b SVG render: flat shapes, bar reindeer" loading="lazy">

*gpt-oss-20b (local): 3.4 KB, 24 s. Flat primitives: rectangles for Santa,
vertical bars for reindeer, no sleigh.*

The 20B model gets the basic layout right but has almost no figure
vocabulary: a red rectangle body, an oval head, three orange bars for
"reindeer", and inverted green triangles that read as arrows rather than pine
trees. It followed the format instruction perfectly.

#### Qwen3.6-35B-A3B

<img src="/santa/qwen3.6-35b-a3b.webp" alt="Qwen3.6-35B-A3B SVG render: good Santa and sleigh, legless reindeer" loading="lazy">

*Qwen3.6-35B-A3B (local): 5.4 KB, 2 m 46 s. Good Santa and sleigh; six
legless reindeer, one behind the sleigh.*

The first recognizably good Santa — hat, beard, belt, waving arm — plus a
movie-set red-and-gold sleigh. The reindeer are the weak point: legless brown
blobs with two thin antennae for antlers, floating in a diagonal line with no
harness. One of them is drawn behind the sleigh body.

#### Qwen3.8-27B

<img src="/santa/qwen3.8-27b.webp" alt="Qwen3.8-27B SVG render: rich scene with overlapping reindeer" loading="lazy">

*Qwen3.8-27B (local): 11.1 KB, 11 m 32 s, 37.9k generated tokens (26.8k of
them "thinking"). The richest local scene — and the reindeer run right through
the sleigh.*

The most detailed local result: layered sky and cloud bands, glow around the
moon, snowfield, fir trees, Santa with face and belt, a gold-trimmed sleigh,
and four reindeer with legs, hooves, antlers and glowing red noses. But the
reindeer overlap each other and the sleigh, so the team reads as one long brown
mass, and Santa appears to sit inside the sleigh body. It is also the only raw
local run that drew visible reins — and the only one that mis-layered them
across the whole team.

#### Qwen4-35B-A3B

<img src="/santa/qwen4-35b-a3b.webp" alt="Qwen4-35B-A3B SVG render: six reindeer with harness, snowy village and lit windows" loading="lazy">

*Qwen4-35B-A3B (local): 12.5 KB, 1 m 46 s, 11.3k generated tokens. A strong
rerun: six `<use>`-ed reindeer with proper harness, snowy village and lit
windows.*

A big step up from its original sample (a sparse 9.4 KB scene): six brown
reindeer built from one reusable `<g>` via `<use>`, leaping in an
alternating-height line with four legs each, antlers, red noses and multiple
harness lines running back to the sleigh. Santa rides with a green sack and a
present; below are two snow-roofed houses with warm lit windows, snow-laden
pines, layers of blue hills, a big cratered moon with a halo, and sparkle
stars. The team is slightly crowded where legs and tails overlap, but it reads
cleanly. The entry was rerun as a single-shot raw llama-server completion so
its prompt and stats are recorded like the other local runs.

#### Inkling-2-Mini

<img src="/santa/inkling-2-mini.webp" alt="Inkling-2-Mini SVG render: full scene with harness and bells" loading="lazy">

*Inkling-2-Mini (local): 16.1 KB. One of the best local results: full scene,
`<use>`-ed reindeer, harness and bells.*

Along with the Qwen4 rerun, one of the strongest local images. Santa waves from
a gold-trimmed red sleigh with gifts, pulled by three reindeer that reuse a
single `<g>` definition via `<use>` with different transforms. Antlers, red
noses, collars, gold bells, harness lines, aurora ribbons, mountains and a
shooting star are all present and correctly placed. Its run notes say the
render was visually checked before saving, so this one may not have been
strictly single-shot.

### Hosted models

#### GLM-5.4

<img src="/santa/glm-5.4.webp" alt="GLM-5.4 SVG render: small clean scene with three reindeer" loading="lazy">

*GLM-5.4 (hosted): 9.4 KB, 800×600. Small and clean; three reindeer, correct
hitch.*

Proof that a low byte count does not mean a bad picture. At 800×600 with a
limited palette, GLM-5.4 produces a recognizable, well-composed scene: Santa
waving, three reindeer with legs and harness, a cratered moon and a handful of
pines. It is the most economical "correct" result in the set.

#### Claude Haiku 5.5

<img src="/santa/claude-haiku-5.5.webp" alt="Claude Haiku 5.5 SVG render: clean scene with reindeer behind the sleigh" loading="lazy">

*Claude Haiku 5.5 (hosted): 10.9 KB. Clean and balanced — but the reindeer team
is behind the sleigh, not pulling it.*

This one looks great at thumbnail size: clean sky and clouds, glowing moon,
soft mountains, nice snow and pines, and four well-drawn reindeer with
antlers, legs, collars and red noses. Look closer and the spatial geometry is
wrong: the team sits to the *left* of the sleigh facing right, so the reindeer
are behind the sleigh, the sleigh runner curls the opposite way, and no tow
lines connect them.

#### GPT-6 Luna

<img src="/santa/gpt-6-luna.webp" alt="GPT-6 Luna SVG render: aurora scene with five reindeer behind the sleigh" loading="lazy">

*GPT-6 Luna (hosted): 12.2 KB. Polished aurora scene and five reindeer — same
hitch error as Claude.*

Polished, with a teal aurora, big moon, gifts, and five reindeer with antlers
and flying legs. It includes `<title>`/`<desc>` metadata. It also repeats
Claude's error: the team is placed to the left of the sleigh while both face
right, with a single curved rein from the lead reindeer's nose back to Santa's
hand. Two of the most "finished-looking" images share the same compositional
bug.

#### DeepSeek v4.1 Flash

<img src="/santa/deepseek-v4.1-flash.webp" alt="DeepSeek v4.1 Flash SVG render: aurora scene with harnessed reindeer" loading="lazy">

*DeepSeek v4.1 Flash (hosted): 17.1 KB. Excellent composition: aurora, layered
mountains, depth, four harnessed reindeer.*

My pick for best size-to-quality outlier. DeepSeek builds real depth: aurora
ribbons, a wide moon glow, layered mountain ranges, rolling snowbands, a pine
line, a lantern on the sleigh, and four leaping reindeer with bodies, running
legs, antlers, tails, red noses and taut harness lines to the sleigh. The SVG
is organized into commented groups by body part. It reads correctly at a
glance.

#### GLM-5.3

<img src="/santa/glm-5.3.webp" alt="GLM-5.3 SVG render: diagonal flight over a snowy village" loading="lazy">

*GLM-5.3 (hosted): 25.2 KB, 1600×900. Long diagonal flight, four leaping
reindeer, a glowing house.*

A clean, wide 16:9 composition: Santa's sleigh at lower left with a trail of
sparkles, four dark slender reindeer leaping diagonally upward, a warm lit
house and snow-laden pines below, and a big cratered moon. Correct direction,
correct harness, strong depth — and calm rather than cluttered.

#### GPT-6.2 Sol

<img src="/santa/gpt-6.2-sol.webp" alt="GPT-6.2 Sol SVG render: storybook scene with village and teddy bear" loading="lazy">

*GPT-6.2 Sol (hosted): 31.1 KB, 1600×1100. Storybook scene with village,
church, teddy bear and four harnessed reindeer.*

The most storybook-like image of the set. Santa rides in an ornate sleigh with
a teddy bear and wrapped presents; four warm-brown reindeer with antlers,
hooves, collars and gold bells pull it across the sky; below is a whole winter
valley with a lit village, church, stream, fence and snow-laden pines, plus a
thin decorative frame. It carries `<title>` ("Christmas Eve over the Winter
Valley") and `<desc>` metadata, and uses 152 paths, 63 `<use>` references and
14 gradients.

#### Gemini 4 Argon

<img src="/santa/gemini-4-argon.webp" alt="Gemini 4 Argon SVG render: rich village scene with aurora and reindeer team" loading="lazy">

*Gemini 4 Argon (hosted): 48.6 KB, 1600×1000. The richest scene: large
reindeer team, aurora, village, bridge and snowflakes.*

The largest file by a wide margin, and the densest illustration: teal aurora,
huge glowing moon, snow-capped mountains, a village with a church and a bridge
over a winding stream, decorated pines, several snowflake designs, and a large
harnessed reindeer team pulling an ornate sleigh full of gifts. With 880 lines
and 23 gradients, it is the largest SVG in the set. Along with GPT-6.2 Sol, it
is the best-executed image in the set.

## Scorecard

| Model | Where | SVG size | What it got right | What went wrong |
| --- | --- | ---: | --- | --- |
| gpt-oss-20b | local | 3.4 KB | Layout | Stacked rectangles; no sleigh; bar reindeer |
| Qwen3.6-35B-A3B | local | 5.4 KB | Santa + sleigh | Legless blob reindeer; one behind sleigh; no harness |
| GLM-5.4 | hosted | 9.4 KB | Clean simple scene | Sparse background; straight-stick legs |
| Claude Haiku 5.5 | hosted | 10.9 KB | Clean, good reindeer | Team behind sleigh; no tow lines |
| Qwen3.8-27B | local | 11.1 KB | Richest local detail | Reindeer overlap sleigh and each other |
| GPT-6 Luna | hosted | 12.2 KB | Polished aurora scene | Team behind sleigh |
| Qwen4-35B-A3B | local | 12.5 KB | Strong scene: 6 reindeer, harness, village | Slightly crowded team |
| Inkling-2-Mini | local | 16.1 KB | Full scene + harness + `<use>` | Slightly busy composition |
| DeepSeek v4.1 Flash | hosted | 17.1 KB | Excellent composition + depth | None obvious |
| GLM-5.3 | hosted | 25.2 KB | Clean diagonal flight + village | Dark, low-contrast reindeer |
| GPT-6.2 Sol | hosted | 31.1 KB | Storybook village + harness | None obvious |
| Gemini 4 Argon | hosted | 48.6 KB | Richest scene, village, bridge | Some overlap in the team/moon area |

## What I take away from this

**1. Syntax is free; composition is hard.** Every model produced well-formed
SVG with a correct `viewBox`. The differences are all semantic: anatomy,
placement, layering, travel direction.

**2. The reindeer are the real test.** They are the only part of the prompt
with genuine spatial structure: a body, four legs in a running pose, antlers, a
tail, a harness connecting them to the sleigh, and a shared direction of
travel. Models below roughly the 9 KB output class fail at least one of those.
The largest runs nail all of them. If you want a one-line test of "can this
model draw a scene", ask for a team pulling something.

**3. File size correlates with quality, but loosely.** The trend from 3.4 KB
(primitives) to 9–12.5 KB (correct scenes, simple to rich) to 16–31 KB (rich
scenes) to 48.6 KB (maximal village) is real. But it is not monotonic:
Claude's 10.9 KB file has more detail than GLM-5.4's 9.4 KB yet gets the basic
hitch geometry wrong. And polish is not correctness — Claude and GPT-6 Luna
both look professional and both put the reindeer behind the sleigh.

**4. Thinking cannot see the canvas.** Qwen3.8 spent 26.8k tokens reasoning
and still drew the reindeer row straight through the sleigh. Reasoning in text
about coordinates and overlaps is not the same as looking at the rendered
result.

**5. The raw runs cannot iterate.** An illustrator sketches, looks at the
canvas, and fixes. The single-shot llama-server runs had no way to render and
inspect, and it shows. (Inkling's notes say it did check its render, and it is
one of the strongest local results — suggestive, though not conclusive on one
sample.)

## How it was run

For the local raw runs, `llama-server` served one model at a time on
`127.0.0.1:8080`. I posted to `/v1/chat/completions` with a large
`max_tokens`, streamed the response so a timeout could not lose the work, and
saved the content to an `.svg` file. Then:

```bash
# local, raw llama-server runs (with an extra format instruction appended)
# ... POST /v1/chat/completions, stream to raw.json ...
jq -r '.choices[0].message.content' raw.json > santa-flight.svg
python3 -c 'import xml.etree.ElementTree as E; E.parse("santa-flight.svg")'
rsvg-convert -w 1200 -h 800 santa-flight.svg -o santa-flight.png
```

Timings for those runs:

| Model | Generated tokens | Wall time |
| --- | ---: | ---: |
| gpt-oss-20b | 2.8k | 24 s |
| Qwen3.6-35B-A3B | 11.5k | 2 m 46 s |
| Qwen4-35B-A3B | 11.3k | 1 m 46 s |
| Qwen3.8-27B | 37.9k (26.8k reasoning) | 11 m 32 s |

The later hosted and agent-harness runs were produced in sessions where the
model could write files directly, starting from the same request sentence.

## Caveats

{{< admonition type=note title="This is not a controlled benchmark" >}}
A few things are not apples-to-apples, and worth keeping in mind:

- **The prompts differed slightly.** The raw llama-server runs had an
  extra format instruction appended ("Respond with only the complete SVG
  document (viewBox 0 0 1200 800) ... no markdown fences"). The later runs were
  asked to save results into a folder because they ran inside an agent session
  with file tools.
- **Some runs may have iterated.** Inkling-2-Mini's notes say the render was
  visually checked before saving; the raw llama-server runs certainly had no
  such feedback.
- **Not everything was recorded.** Token counts and wall-clock times exist for
  the four raw local runs above; the hosted models and Inkling-2-Mini were not
  instrumented.
- **Output dimensions vary.** Early local runs were 1200×800; later ones chose
  their own viewBox (800×600, 1600×900, 1600×1000, 1600×1100). DeepSeek's PNG
  was rendered at 2×. All gallery images here are scaled to 1200 px wide for
  display.
- **"Best" is my eye.** The gallery is there so you can disagree.

Treat the ranking as anecdotal, not a leaderboard.
{{< /admonition >}}

## What I would try next

The obvious next step is a closed loop: render the SVG, look at it — with a
vision model or a simple pixel/overlap check — and ask the model to fix the
problems, then render again. An artist never ships the first sketch; a
text-only SVG generator has no choice. It would be interesting to see whether
one round of visual feedback fixes more than another 30B parameters.

Merry Christmas, and may your reindeer stay in front of your sleigh.
