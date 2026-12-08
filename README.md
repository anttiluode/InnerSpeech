# Inner Speech?

**How an unspoken word can shape what comes next.**

> **Paper (Dec 8 2026): [Inner Speech? Now and later directions in the Jacobian space of three small language models,
> the heads that carry them, and the tests that would decide what they are](paper/main.pdf)** (PDF, 15 pages).
> LaTeX source in [`paper/main.tex`](paper/main.tex); every figure is drawn from the run files in [`data/`](data) by
> [`paper/figures.py`](paper/figures.py).

A word can matter now without being the word to say now.

You want to tell someone "I missed you". The words are ready, but it isn't the moment. The thought doesn't sit idle,
though. It colours what you ask and which memory you bring up, and when the opening comes, you recognise it. Two
people who know each other well finish each other's sentences for a similar reason: each is carrying where the
sentence is going, not just its next word.

This repository asks whether language models have a measurable version of that **weighting** between *say it now*
and *keep it in play for later*, and what carries the "later" part forward. It is the write-up of
[OffsetResolvedJspaceLens](https://github.com/anttiluode/OffsetResolvedJspaceLens), where every experiment was
pre-registered and run. This repo adds the reading, one descriptive analysis, and the tests that come next.

## The idea in one picture

![Where a push can go](paper/fig/grid.png)

The [Jacobian lens](https://transformer-circuits.pub/2026/workspace/) (Gurnee et al. 2026) gives every word a
direction at every layer: the push that most raises the word's probability. Gurnee's team showed these directions
hold what a model is "poised to say", including things it holds in mind while writing something else. But the lens
**adds up** the word's pull on the next token and its pull on every later token. We split the two apart:

```
v_w(l)  =  now_w(l)  +  later_w(l)
           tau = 0      tau >= 1 (weighted by how many positions have a readout that far on)
```

A push reaches the next-token prediction by going straight up its own column. To reach any later prediction it has
to cross to another column, and **only attention heads cross columns**. So the "later" part travels by attention
exactly, not approximately.

## What we found (Qwen3-1.7B / SmolLM2-1.7B / OLMo-2-1B)

**1. The weighting follows one depth schedule in all three models.** Near the input the lens is 19 / 25 / 27% "now";
near the output it is 85 / 80 / 72%. Early layers write for the text to come; late layers write for the next token.

![The weighting by depth](paper/fig/weighting.png)

**2. Pushed with equal force, the two directions weight time differently.** This is the "weighting" view, the
ratio of a push's lift 5-16 tokens later to its lift at the next token (computed after the runs, from their files):

| lift 5-16 later / lift at next token | Qwen3 | SmolLM2 | OLMo-2 |
|---|---|---|---|
| now direction | 0.042 | 0.010 | 0.013 |
| random direction | 0.046 | 0.061 | 0.053 |
| full J-lens direction | 0.124 | 0.099 | 0.085 |
| **later direction** | **0.189** | **0.228** | **0.177** |

Both directions act on the present. "Later" is not silence; it spreads its weight across the tokens to come. The
pre-registered test (P34, 3 of 3): "now" wins at the next token by +3.17 / +1.22 / +1.39 nats, "later" wins 5-16
tokens on by +0.19 / +0.52 / +0.24.

**3. Depth sets the reach.** A push early in the network keeps its effect for longer: in Qwen3, 68% of the near lift
survives at offsets 29-40 for a push at depth 0.10, 15% at depth 0.95. The deeper a thought enters, the shorter its
horizon.

**4. Eight heads carry the later part.** Chosen on 100 words, tested on 100 others: restoring the top 8 heads removes
58 / 70 / 68% of the delayed effect; 8 random heads from the same layers remove 0-3%. That is 1-3% of each model's
heads.

| model | the relay heads |
|---|---|
| Qwen3 | L18H12, L17H6, L15H8, L10H6, L24H2, L14H4, L16H5, L19H6 |
| SmolLM2 | L13H19, L16H1, L8H13, L17H11, L18H15, L15H24, L14H10, L20H23 |
| OLMo-2 | L11H6, L10H1, L13H11, L15H12, L15H8, L6H0, L6H2, L9H1 |

**5. Their weights are tuned to "later", not to "now".** Read from the weights alone, these heads pass the later
direction on at 1.53 / 2.13 / 1.47x the rate of a random direction (random heads: about 1.0x), and the now direction
no better than any other head does. On a real push the same holds (1.39 / 2.62 / 1.78x vs 1.09 / 1.26 / 1.31x). The
heads do respond to a "now" push, just not specially.

![The carriers](paper/fig/heads.png)

### The directions, nailed down

At a layer, each word has two directions in J-space: **now**, the averaged same-position Jacobian pulled back from
the word's output row, and **later**, the weighted sum of the averaged Jacobians to later positions. They are
distinct (median angle 72-78 degrees), their balance follows a depth schedule shared by three model families,
pushed with equal force they weight time differently, and the later part travels through a few heads whose
value-output weights are tuned to it.

## What it is not

- **Not a plan.** One push along "later" does not make a model *say* the word later in free generation. Even at a
  dose where "now" puts the word into the text most of the time (OLMo-2), the pure later push (its "now" part
  removed) produced a late mention in 0.2% of trials, the same as a random push. An influence can reach into the
  future without organising a path toward it.
- **Not a cross-fade.** The 70-degree turn of word directions through depth is not a shifting blend of now and
  later; each part turns on its own.
- **Not, by itself, word-specific computation.** Recognising words across models by how they move through depth is
  matched, and beaten, by synthetic words that do no word-specific moving.
- **Thin:** the same heads may carry a story detail (foam vs stone) into its consequence, but these small models
  barely know the physics.

## What was already known (credit)

- **Gurnee et al. 2026** defined the J-lens and J-space, the self-only and future-only variants (the future-only one
  "isolates the broadcast component"), and *broadcast heads* chosen by how strongly their weights pass J-lens
  directions on. Our weight test is essentially theirs, applied separately to the two parts.
- **Ostrow et al. 2026** built lenses that emphasise different time scales. **Yan et al. 2026** found short-horizon
  Jacobian energy dominating late layers.
- **Lindsey et al. 2025** showed a model planning a rhyme word before writing the line, and rewriting the line when
  the plan is changed. **Murphy & Brostow 2026** aligned J-spaces across 45 models with one rotation.

What is ours: the depth schedule in three families, the causal timing difference at a real dose, heads chosen by
behaviour on held-out words and then found tuned to the future-only part (not the self-only part) in their weights,
and the failures. Small, checked three ways, honest about its size.

## Reading it as inner speech (interpretation)

- **Speakable but unspoken.** J-space is close to a working definition of inner speech: word-shaped, reportable,
  mostly unsaid. One theory treats inner speech as the prediction of speech that never happens (Jones & Fernyhough
  2007).
- **The weighting.** Speaking narrows toward the mouth: message, then words, then articulation (Levelt 1989). The
  depth schedule has that shape. In the model the mouth is at the top, so what lines up with the brain's forecast
  hierarchy (Caucheteux et al. 2023) is distance from output.
- **The carrying.** The key-value cache holds every past position silently until a head reads it, like
  *activity-silent* working memory (Stokes 2015). The relay heads are the reads; the hard part isn't holding, it's
  *when to read*.
- **Waypoint or bias.** In the rhyme experiments a destination shaped the approach. That is a waypoint. Our push gave
  a bias. Crossing from one to the other is the open problem.
- **The qualia candidate, stated so it can be tested:** *a process in which a system generates word-readable content,
  weights it across time, and uses it to shape its own later activity.* The pieces measured here are parts of that
  process, and across tokens they give the model a loop a single pass lacks. Whether anything is felt is not
  something these measurements reach.

## Platonic space and the clock

Murphy & Brostow align the **sums**. Agreement of the sums says nothing about the split: if `R(a_A + b_A) = a_B + b_B`,
model B could still have `a_B = R a_A + d` and `b_B = R b_A - d` for any `d`. So the missing measurement is the timing
contrast `c = now - later`. The question: **does a rotation fitted without any timing information also carry the
clock?** If a rotated "later, not now" push keeps its timing in another model, two models agree not only on what a
word is, but on how to keep it in play while something else is being said. Following Gröger et al., score that by
neighbours against shuffled labels; following Koepke et al., report coarse agreement apart from fine.

## Tests that would decide it (not run yet)

Each will be written into code with thresholds before it runs. Where a 1-2B model can't do the task reliably, the
fallback is a larger model that fits on the same 12 GB GPU (e.g. Qwen3-4B).

1. **A silent calculation, swapped.** Two matched prompts: work out a sum silently (different answers, not in the
   prompt) while copying the same sentence. Swap the relay heads' outputs between the two runs during the copying.
   Then a continuation where the answer decides a choice. *Prediction:* copying unchanged, the choice moves toward
   the donor's answer, more than with random heads. This is the closest test of "a thought the model formed itself,
   held while doing something else, carried by these heads".
2. **The rhyme as a waypoint.** On couplets the model completes correctly: read the planned rhyme word with the offset
   lens at the line break (is it in the later part?), swap only its later part, and see whether the *words in between*
   change to lead to the new rhyme. Restore the heads during the line: does the plan stop steering? An observer who sees
   only the middle words, ending hidden, should be able to tell the destination.
3. **Timing across models.** Fit the rotation on whole directions, freeze it, and test on held-out words whether it
   carries the timing contrast, and whether a rotated "later, not now" push keeps its timing in the other model.
4. **Senders or gatherers.** Compare the share of the delayed effect whose *first* crossing goes through the eight
   heads with the share lost by restoring them. Equal: they send. Small first-crossing share: many routes converge
   through them.
5. **Are they retrieval heads?** Score every head with Wu et al.'s (ICLR 2025) copy-paste retrieval score and compare
   within layers.
6. **The key under the flowerpot.** Two objects, two hiding places, assignment swapped between matched stories; later
   someone looks for one. Swap the heads only where the later cue is read. Does the predicted place follow the swap?
7. **A neutral ping.** Two passages differing in one earlier detail; much later, the same content-free nudge to both.
   Does the *response* reveal which detail was there (as Wolff et al. 2017 did in people)?
8. **Event time vs token distance.** Vary the tokens between cue and consequence with the event fixed, and the story
   time with the tokens fixed (an ice cube in a warm room). Does the weighting follow words or events?

Cheap checks with no new lens: recompute angles in the metric of real hidden-state variation; measure each word's
independent "later" leverage; compare how fast the reach decays with how fast word statistics decay in text.

## Files

```
paper/main.tex, main.pdf   the paper
paper/figures.py           draws every figure from data/ (python paper/figures.py from the repo root)
paper/fig/                 figures (PDF for the paper, PNG for this page)
data/<model>/*.json        run files copied unchanged from OffsetResolvedJspaceLens/runs (Dec 8 2026)
```

Build: `cd paper && latexmk -pdf main.tex`.

## Credits

Antti Luode asked the questions: splitting the lens by time, the weighting between now and later, waypoints, and
the inner-speech reading. He ran every experiment on his own RTX 3060. Claude (Opus 5.5) wrote the code,
pre-registrations, analyses and the paper. Astra and Sol (ChatGPT) and Neon (Gemini) reviewed designs and results; the
gauge argument, the crossover and leverage formulas, the sender/gatherer distinction and most of the tests above came
from Astra. December 8 2026.
