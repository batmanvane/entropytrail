# Temperature sweep: T = 0.7 and T = 0.5 vs T = 1.0

Frozen comparison plan: `docs/METHODS.md`, section "Temperature sweep comparison (frozen 2026-11-23)", D-037. Numbers from `summary.json` (this folder, `scripts/compare_temperatures.py`); per-temperature H-tests in `results/analysis/` (T = 1.0) and `results/qwen35-9b-bf16-mlx-t0p7-a31fc218/analysis/` (T = 0.7).

Data: 420 apps per temperature (21 prompts × 20 samples, prompt set v1), WP4 render v1, Claude ratings protocol v1.2 + v1.3 novelty calibration (Claude in Chrome, sonnet; D-030/D-032). No human ratings in the sweep.

## Primary comparisons (one family, Holm m = 3, one-sided)

| | Model | Effect of T = 0.7 | 95 % CI | p (one-sided) | p Holm | Result |
|---|---|---|---|---|---|---|
| C1 apps that render | logit, cluster-robust by prompt | +1.60 log-odds (90.7 % vs 68.6 %) | 1.29 – 1.91 | 8·10⁻²⁵ | 2·10⁻²⁴ | supported |
| C2 ensemble screen spread | OLS, paired by prompt (42 values) | −0.037 (0.123 vs 0.159) | −0.047 – −0.026 | 3·10⁻⁷ | 6·10⁻⁷ | supported |
| C3 calibrated novelty (Claude) | MixedLM, prompt random effect | −0.03 (1.80 vs 1.83) | −0.16 – 0.09 | 0.30 | 0.30 | not supported |

Lowering the temperature from 1.0 to 0.7 makes far more apps run and makes the 20 apps of a prompt look more alike, but Claude's calibrated novelty does not drop. Caveat (frozen plan): novelty is calibrated within each temperature's 20 apps of a prompt, so C3 compares two relative scales; a lower spread of ideas can hide behind a re-centred scale.

## Secondary (descriptive, not in the family)

| measure (mean) | T = 1.0 | T = 0.7 |
|---|---|---|
| app tokens | 4,390 | 3,721 |
| fork share (H ≥ 2 bits) | 0.023 | 0.011 |
| late JS surprise | 0.014 | 0.002 |
| fork surprise | 2.74 | 1.95 |
| path action per token | 0.335 | 0.137 |
| Claude functionality (1–5) | 2.14 | 2.75 |
| Claude ui / ux | 3.07 / 1.97 | 3.26 / 2.45 |
| checklist share (tight prompts) | 0.71 | 0.83 |

Per-temperature H-tests (T = 0.7, secondary): H1 holds (96.4 % of apps reject unimodality vs 97.1 %); H2 holds (loose prompts +0.074 screen spread, CI 0.042 – 0.107, vs +0.098 at T = 1.0); late JS surprise lowers the odds of rendering (p one-sided 0.003); with Claude ratings (exploratory) late JS surprise lowers functionality (p 0.016) and fork surprise raises calibrated novelty (p 0.004), as at T = 1.0.

Rating-process notes: first-pass raters at T = 0.7 wrote each file right after the test (from the 4th prompt on) and game raters were told how to hold keys via dispatched events; calibration depth matched T = 1.0 (about 1–2 minutes per prompt, mostly start screen plus source).

## T = 0.5 vs T = 1.0 (added 2026-12-03, Robert's decision D-040)

Same frozen plan, its own Holm family (m = 3, one-sided). Data: `qwen35-9b-bf16-mlx-t0p5-c9bce32f`, 420 apps; Claude ratings with the T = 0.7 dispatch text (protocol field v1.2, calibration v1.3). H-tests for T = 0.5 in `results/qwen35-9b-bf16-mlx-t0p5-c9bce32f/analysis/`.

| | Effect of T = 0.5 | 95 % CI | p (one-sided) | p Holm | Result |
|---|---|---|---|---|---|
| C1 apps that render | +2.09 log-odds (94.0 % vs 68.6 %) | 1.74 – 2.43 | 2·10⁻³² | 5·10⁻³² | supported |
| C2 ensemble screen spread | −0.050 (0.109 vs 0.159) | −0.070 – −0.031 | 1·10⁻⁵ | 2·10⁻⁵ | supported |
| C3 calibrated novelty (Claude) | −0.11 (1.72 vs 1.83) | −0.22 – 0.01 | 0.031 | 0.031 | supported |

At T = 0.5 all three hold: more apps run, the apps of a prompt look even more alike, and now Claude's calibrated novelty also drops (small: a tenth of a scale point; same caveat as above — each temperature is calibrated on its own scale, so the drop is, if anything, understated).

| measure (mean) | T = 1.0 | T = 0.7 | T = 0.5 |
|---|---|---|---|
| app tokens | 4,390 | 3,721 | 3,519 |
| fork share (H ≥ 2 bits) | 0.023 | 0.011 | 0.010 |
| late JS surprise | 0.014 | 0.002 | 0.0002 |
| fork surprise | 2.74 | 1.95 | 1.65 |
| path action per token | 0.335 | 0.137 | 0.102 |
| Claude functionality (1–5) | 2.14 | 2.75 | 2.94 |
| Claude ui / ux | 3.07 / 1.97 | 3.26 / 2.45 | 3.30 / 2.63 |
| checklist share (tight prompts) | 0.71 | 0.83 | 0.86 |

Per-temperature H-tests (T = 0.5, secondary): H1 holds (94.3 % of apps reject unimodality; code only 91.9 %); H2 holds (loose prompts +0.073 screen spread, CI 0.042 – 0.105). The secondary links weaken as the tails thin out: late JS surprise → fewer renders p one-sided 0.042; fork surprise → ensemble rarity p 0.098; with Claude ratings (exploratory) late JS surprise → functionality p 0.043, fork surprise → calibrated novelty p 0.45 (at T = 1.0 and 0.7 this was significant).

**Exploratory: "works and new" (not pre-registered).** P(F) = share with Claude functionality ≥ 4, P(N) = calibrated novelty ≥ 4, P(G) = both; per-prompt means, 95 % bootstrap over the 21 prompts.

| | T = 1.0 | T = 0.7 | T = 0.5 |
|---|---|---|---|
| P(F) | 0.155 (0.076 – 0.245) | 0.300 (0.214 – 0.388) | 0.367 (0.250 – 0.488) |
| P(N) | 0.057 | 0.062 | 0.040 |
| P(G) | 0.002 (1 app) | 0.010 (4 apps) | 0.007 (3 apps) |
| P(F)·P(N) (independence) | 0.009 | 0.019 | 0.015 |
| Spearman ρ(functionality, novelty) | −0.25 | −0.15 | −0.20 |

Working and novel apps are rare at every temperature and rarer than independence predicts (function and novelty trade off). Lower T keeps raising P(F) but P(N) falls at 0.5, so P(G) does not keep growing; with 1–4 hits per temperature the counts cannot locate an optimum.

Rating-process notes (T = 0.5): app server on 127.0.0.1:8772 (8770 now belongs to another service); one rater (tool-tight-02) did not read the console, so console_errors there is from source reading; one rater (tool-tight-03) judged ui from source with few screenshots; calibration depth as before (mostly start screen plus source).

## Cross-temperature blind novelty (D-041) — exploratory

*Exploratory, defined after the frozen C3 result was seen; not in any Holm family. Claude ratings, not human ratings.* For each prompt the 60 apps of the three temperatures were pooled, shuffled and served under blind ids (`scripts/novelty_cross.py`, key in `/Volumes/Data/entropytrail/_novelty-cross/`); one sonnet agent per prompt opened every app in Chrome (start-screen screenshot plus source) and scored novelty 1–5 on **one common scale** for the pool, without knowing temperatures. Numbers from `novelty-cross.json`, per app in `novelty-cross.csv`.

| | T = 1.0 | T = 0.7 | T = 0.5 |
|---|---|---|---|
| mean novelty (common scale) | 2.16 | 1.59 | 1.40 |
| effect vs T = 1.0 (MixedLM, prompt random effect) | | −0.57 (−0.68 – −0.46), p 2·10⁻²⁴ | −0.76 (−0.87 – −0.65), p 1·10⁻⁴² |
| share with novelty ≥ 4 | 14.3 % | 3.6 % | 1.9 % |
| mean novelty, tight / loose / open prompts | 1.73 / 2.36 / 2.87 | 1.34 / 1.69 / 2.03 | 1.17 / 1.49 / 1.78 |
| "works and new" (functionality ≥ 4 and cross novelty ≥ 4) | 0.5 % (2 apps) | 0.2 % (1) | 0 % (0) |

On a common scale the loss of novelty with lower temperature is large and holds in 20 of 21 prompts — C3's null result at T = 0.7 came from calibrating each temperature on its own scale, as the frozen plan's caveat warned. With the common scale the exploratory "works and new" share no longer favours lower T: lower T trades novelty for function almost one for one, and function and novelty stay negatively related within each temperature (Spearman ρ −0.26 / −0.16 / −0.13).

Process notes: the first agent for edu-tight-01 scored mostly from scripted source reading; its file was moved to `_novelty-cross/superseded/` and the prompt re-run with every app opened in Chrome (all later agents were told so). One run (edu-tight-02) was stopped by a model safeguard and re-run unchanged; one (free-01) was resumed after the session process exited. Most agents took one start-screen screenshot per app and no interaction shots.

## Semantic entropy over ideas (D-042) — exploratory

*Exploratory, defined after the frozen analyses; not in any Holm family; Claude clustering, not human.* The one-line idea descriptions written by the D-041 raters (60 pooled apps per prompt) were grouped into idea classes by one sonnet agent per prompt, blind to temperature (`docs/semantic-cluster-brief.md`, `scripts/semantic_entropy.py`; clusters in `/Volumes/Data/entropytrail/_novelty-cross/clusters/`). Semantic entropy H_sem is the entropy (bits) of the class distribution of a temperature's 20 apps of a prompt; H_sem_mm with Miller–Madow correction. Numbers from `semantic-entropy.json`, per prompt in `semantic-entropy.csv`.

| | T = 1.0 | T = 0.7 | T = 0.5 |
|---|---|---|---|
| H_sem, mean over prompts (bits) | 2.50 | 1.93 | 1.56 |
| H_sem, Miller–Madow | 2.79 | 2.13 | 1.71 |
| idea classes among 20 apps, mean | 9.1 | 6.7 | 5.2 |
| share of the largest class | 41 % | 53 % | 60 % |
| H_sem tight / loose / open prompts | 1.29 / 3.28 / 3.75 | 0.65 / 2.80 / 3.15 | 0.44 / 2.30 / 2.69 |
| vs T = 1.0, paired by prompt | | −0.57 bits (median −0.42), lower in 18 of 21, Wilcoxon p 4·10⁻⁶ | −0.94 bits (median −0.85), lower in 19 of 21, p 2·10⁻⁶ |

Lowering the temperature narrows the space of *ideas*, not only of tokens: at T = 0.5 a prompt's 20 apps fall into about five ideas, with 60 % in the most common one. Openness dominates temperature (tight prompts collapse to nearly one idea at T = 0.5; open prompts keep ~2.7 bits). This agrees with H2 (loose > tight spread) and with the cross-temperature novelty above, measured on a different input (idea lines instead of scores).

Caveats: clustering rests on one-line descriptions written by the D-041 raters (mostly start screen plus source), so it sees ideas only as finely as those lines; one agent per prompt, no second rater, so class granularity varies between prompts (game-tight-01: 1 class for 60 apps; tool-loose-03: 37 classes). Both temperatures of a prompt are clustered in the same pool, so the comparison within a prompt is on one granularity.

## Stopping and entropy over position (D-042) — exploratory

*Exploratory, defined after the frozen analyses, not in any Holm family.* Every grid app of the three
temperatures (3 × 420) was fed back through the model once (`et rescore`, teacher forcing, chunk 256);
per position the stop probability (all end ids) under the model and under the sampling distribution
at the condition temperature. Numbers from `stopping.json`, per app in `stopping-per-app.csv`, curves
in `stopping-curves.csv`. Forced vs recorded H differ by the known bf16 chunked-prefill noise of D-021
(per-app p99 |dH| median 0.05 bits), far below the effects below.

| | T = 1.0 | T = 0.7 | T = 0.5 |
|---|---|---|---|
| finish: end token / token limit | 419 / 1 | 419 / 1 | 419 / 1 |
| length, median tokens (10 %–90 %) | 3998 (2144–7105) | 3577 (1985–5647) | 3378 (1983–5369) |
| length, mean ± SD | 4403 ± 2090 | 3733 ± 1547 | 3530 ± 1436 |
| P(premature stop) per app, median (sampling distribution) | 2·10⁻⁴ | 1·10⁻⁶ | 2·10⁻⁹ |
| same, untempered model on the same text | 2·10⁻⁴ | 1·10⁻⁴ | 9·10⁻⁵ |
| apps with P(premature stop) > 0.1 | 0 | 0 | 0 |
| P(stop) at the first position after `</html>`, median | 1·10⁻⁵ | 1·10⁻⁸ | 4·10⁻¹² |
| tokens after `</html>` until the end token, median | 3 | 3 | 3 |
| JS entropy slope over JS position, median (share < 0) | −0.040 (62 %) | −0.060 (71 %) | −0.064 (75 %) |
| same without the last 10 % of JS tokens | −0.027 (55 %) | −0.050 (65 %) | −0.051 (69 %) |

Slopes in bits of untempered entropy per unit of relative position within the JS code.

- **Stopping is not a source of failure.** The model essentially never stops while the document is
  still open: even at T = 1.0 the median app had a 0.02 % chance of a premature end, and no app
  exceeded 10 %. Lower temperature drives this further towards zero; on the untempered scale the
  same texts carry ~10⁻⁴, so the drop comes from sharpening, not from different text.
- **The end is a fixed ritual.** After `</html>` the model does not stop at once (P(stop) 10⁻⁵ to
  10⁻¹²) but emits a short tail (median 3 tokens: newline, closing fence) and then stops with
  P ≈ 1. Length differences between temperatures therefore come from content, not from the stop:
  lower T gives shorter and less variable apps (SD 2090 → 1436 tokens).
- **Entropy falls through the JavaScript, and not only because of closing boilerplate.** The
  within-JS slope is negative in 62–75 % of apps; dropping the last 10 % of JS tokens (closing
  braces, init calls) shrinks it by about a fifth to a third but keeps the sign and most of the
  size, more so at lower T. Read with H1: the code locks in as it goes, beyond the mechanical end.
- **By section** (mean H per position bin, first / middle / last tenth): text falls steeply
  (T = 1.0: 0.37 → 0.29 → 0.08 bits), HTML is near-deterministic except in the middle (markup
  content), within-JS H falls 0.30 → 0.25 (T = 1.0) and 0.19 → 0.12 (T = 0.5).

Caveats: stop probabilities come from one teacher-forced pass with chunked prefill (bf16 noise
≈ 0.05 bits in H, i.e. small relative errors in very small probabilities); "premature" is defined by
the final `</html>`, so a stop inside a later `<script>` would not count; slopes are per app and not
weighted by JS length.
