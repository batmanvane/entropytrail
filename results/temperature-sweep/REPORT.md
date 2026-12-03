# Temperature sweep: T = 0.7 vs T = 1.0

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
