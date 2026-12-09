# Methods

All information quantities are in bits (log base 2). Let p be the full next-token distribution at step t and x_t the sampled token.

- **Entropy H** = −Σ p log₂ p
- **Surprisal S** = −log₂ p(x_t)
- **Varentropy** = Var_p[−log₂ p] = Σ p (log₂ p)² − H²
- **Margin** = log₂ p(top1) − log₂ p(top2)

## Implementation notes (`src/entropytrail/stats.py`)

- Logits and log-softmax are computed in float32 from a float32 copy of `lm_head` (condition field `logits_precision: float32`); the transformer body stays bf16.
- Input is the natural-log probability vector from `generate_step` (log-softmax of the logits). With the float32 head it is already float32 (the cast to float32 in `stats.py` only matters for a condition with `logits_precision: native`, where log-probs are in the model dtype bf16); it is converted to bits by dividing by ln 2, and all four quantities are computed on device in float32.
- Entries with p = 0 (log-prob = -inf) contribute exactly 0 to H and to the second moment (`where(p > 0, ..., 0)`), so no NaNs arise. Varentropy is clamped at 0 against rounding.
- Surprisal S uses the log-prob of the token actually emitted (or, in teacher forcing, the forced token).
- Margin uses the two largest log2 probabilities (top-1 minus top-2); 0 if the vocabulary has a single entry.
- Top-k: k = min(20, V), found with `argpartition` and then sorted descending; stored as token ids (int32) and log2 probabilities (float32).

## Precision

Recorded values are the exact sampling distribution: the transformer body runs in bf16, the head (float32 copy of `lm_head`) and the log-softmax in float32. A chunked teacher-forced recomputation (chunk > 1) differs from the recorded values because the bf16 body kernels round differently for different chunk sizes; measured on 1500 tokens of the smoke app (chunk 512): p99 |dH| 0.044, p99 |dS| 0.083, max |dH| 0.095, max |dS| 0.254 bits. Compare against recorded values only by recomputing token by token (chunk = 1), which reproduces them exactly (decision D-021).

## Outcome measures (WP4, defined 2026-11-22, before any fork rollout existed)

See D-034 for the render procedure and models. With e_load, e_interact the L2-normalised image embeddings of an app's two screenshots:

- **screen embedding** s = (e_load + e_interact) / ‖e_load + e_interact‖
- **screen distance** d_s(a, b) = clip(1 − s_a·s_b, 0, 1)
- **outcome distance** d(a, b) = 1 if exactly one of a, b renders, else d_s(a, b) (spec §5.4; used for fork importance)
- **ensemble spread** of a prompt = mean of d_s over all pairs of its apps; **ensemble rarity** of an app = mean d_s to the other apps of its prompt (no render rule, as worded in the frozen plan; the render-rule variant is reported alongside)
- code and fingerprint spread/rarity: the same with the cosine distance of code embeddings and with `fingerprint_distance` (mean of tag-histogram cosine distance and Jaccard distances of JS function names and CSS colours)

## Analysis plan (frozen 2026-11-20)

Approved by Robert on 2026-11-20 (D-028); amended the same day before any grid data existed (D-029: forks counted in code only, comments reported separately). Committed before the main grid (prompt set v1) was generated — light pre-registration per spec §6. Changes after this date need a dated DECISIONS.md entry; the original stays visible in git history.

### Data and units

- Condition `qwen35-9b-bf16-mlx-1195d88b`, prompt grid v1 (21 prompts), 20 samples per prompt → 420 apps.
- Unit of analysis: the app (one sample). Prompts are a random effect; domain (education / game / tool / free) and openness (tight / loose / open) are fixed effects.
- Token-level values are the recorded ones (exact sampling distribution, D-021). Any recomputation that is compared with them uses chunk=1.
- Only the app part counts: tokens from the start of the extracted HTML to its end. Apps without extracted HTML are kept in the outcome tables (as "no HTML") but excluded from token-level measures.
- Truncated runs (`finish_reason = max_tokens`) are included and flagged; a sensitivity analysis repeats each primary test without them.

### Definitions used below

| Name | Definition |
|---|---|
| comment token | token whose first character lies inside a comment: JS/CSS `// …` and `/* … */`, HTML `<!-- … -->`; detected by a scan that ignores comment markers inside string literals and URLs *(amendment 2026-11-20, D-029)* |
| code token | any token of the app that is not a comment token |
| fork | **code** token with H ≥ 2 bits *(amendment 2026-11-20, D-029; originally any token)* |
| comment fork | comment token with H ≥ 2 bits (secondary measure, reported separately) |
| fork share | forks / code tokens of the app |
| relative position | token index / app length (0 = start, 1 = end) |
| ensemble spread | mean pairwise distance between the 20 apps of a prompt (screenshot embedding, cosine) |
| ensemble rarity | mean distance of an app to the other 19 apps of its prompt |
| fork importance | spec §5.4: alternative-vs-same-token outcome distance minus the same-token noise floor |
| late JS surprise | share of code tokens in the last third of the app's JavaScript with S ≥ 4 bits (comments excluded, D-029) |
| fork surprise | mean S over the app's forks |

Thresholds (2 bits, 4 bits, last third) are fixed here so they cannot be tuned after seeing data.

### Primary tests (one per hypothesis, Holm-corrected across H1–H5, α = 0.05)

**H1 – bimodality.** Per app: Hartigan's dip test on log10(H + 10⁻³). Support if the dip test rejects unimodality (p < 0.05) in ≥ 80 % of apps. Reported alongside: share of tokens with H < 0.1 bits, fork share and comment-fork share, by domain and openness. The dip test runs on all tokens (H1 concerns the whole distribution); a secondary run uses code tokens only.

**H2 – openness moves forks.** Outcome: ensemble spread per prompt (21 values). Model: linear regression spread ~ openness + domain. Support if loose > tight (one-sided). Secondary (not part of the Holm family): median relative position of the 10 highest-H forks per app, mixed model ~ openness + domain + (1 | prompt); expected earlier for loose/open.

**H3 – entropy ≠ consequence.** Data: fork experiments (subset, spec §5.4), forks selected among code tokens (D-029). Outcome: fork importance per fork. Model comparison: importance ~ H vs importance ~ H + relative position + section, both with (1 | app). Support if the larger model is better (likelihood-ratio test) **and** Spearman ρ(H, importance) < 0.5.

**H4 – usefulness.** Outcome: mean human usefulness rating per app (only apps with ≥ 3 ratings). Primary predictor: late JS surprise. Model: rating ~ late JS surprise + domain + openness + (1 | prompt). Support if the coefficient is negative (one-sided). Secondary: renders yes/no and prompt adherence (tight prompts) with the same predictor.

**H5 – novelty.** Outcome: mean human novelty rating per app (≥ 3 ratings). Primary predictor: fork surprise. Model: rating ~ fork surprise + domain + openness + (1 | prompt). Support if positive (one-sided). Secondary: ensemble rarity as outcome; path action (Σ S, per token) as alternative predictor.

### Rules

- Every analysis not listed above is exploratory and labelled as such in notebooks and reports.
- Null results are reported with effect sizes and confidence intervals.
- Changes after freezing get a dated entry in DECISIONS.md with the reason, and the original stays visible in git.
- Ratings: apps shown in random order, blind (spec §9); the rating sample is stratified by prompt (≈ 5 apps per prompt → ≈ 100 apps, D4). If fewer than 3 ratings per app are reached, the sample is reduced stratified by prompt rather than relaxing the ≥ 3 rule; the reduction is logged in DECISIONS.md.

## Human ratings and agreement with Claude (frozen 2026-11-26, D-043)

Added before any human rating exists. Raters: one blind session with students instead of a public phase; everything else in H4/H5 and the rules above is unchanged. Sample: `results/rating-sample.csv` (105 apps, seed 43, 5 per prompt, T = 1.0).

**Primary (unchanged):** H4 and H5 exactly as above, on the sample apps with ≥ 3 human ratings.

**Secondary – agreement (not in the Holm family):** per sample app, the human mean is compared with the Claude rating of the same app (`results/ratings-claude.csv`):

| human (mean per app) | Claude | statistic |
|---|---|---|
| usefulness | functionality | Spearman ρ, 95 % CI by bootstrap over prompts (resample prompts, 2,000 draws, seed 43) |
| novelty | novelty_calibrated | same |
| works (yes = 1, partly = 0.5, no = 0) | functionality | same |

Human inter-rater reliability per question: ICC(1,k) with k = mean number of ratings per app (one-way random effects; apps with ≥ 3 ratings). **Reading:** the Claude rating counts as an adequate stand-in for a question if ρ ≥ 0.5; it is reported together with the human ICC as the ceiling. If adequate, the exploratory Claude-based H4/H5 analyses on all 420 apps (and the temperature sweep's Claude outcomes) are reported as backed by this agreement; they stay exploratory.

**Also reported:** H4/H5 models fitted with the Claude ratings restricted to the sample apps, side by side with the human result (exploratory).

### Amendment D-044 (2026-11-26, before any session rating): rater adjustment

- **Data:** all ratings except the pilot rater (`r-1d0e1b61-fba9-49d4-92a3-66e1a478e616`, D-044). Anchor apps k1–k3 (`results/rating-anchors.csv`) are rated by everyone first.
- **H4/H5 primary (replaces the per-app mean model):** linear mixed model per rating, `rating ~ predictor + domain + openness + (1 | prompt) + (1 | app) + (1 | rater)` (statsmodels MixedLM, crossed random intercepts as variance components), fitted on the ratings of the sample apps **and** the anchor apps (the anchors are T = 1.0 grid apps with their own landscape measures; they link the raters). Predictor, direction, one-sided test and Holm slot unchanged. The ≥ 3 ratings rule applies to the sample apps.
- **Sensitivity:** (a) the frozen per-app mean model (sample apps with ≥ 3 ratings); (b) the per-rating model without anchor ratings.
- **Agreement with Claude:** the human value per app is the rater-adjusted app score, i.e. the app's random intercept plus the intercept from `rating ~ 1 + (1 | app) + (1 | rater)` fitted on sample and anchor ratings; the plain mean per app is reported alongside. Statistics and the ρ ≥ 0.5 reading unchanged. Anchor apps are excluded from the agreement correlation.
- **Reliability:** ICC as before, plus the rater variance share from the per-rating model.

## Implementation notes (WP6, 2026-11-22)

Code: `src/entropytrail/analysis/measures.py`; table: `results/app-measures.csv` (one row per app).

- **App part:** tokens whose first character lies in the extracted HTML (`extract.app_span`); `rel_pos` = index among app tokens / number of app tokens.
- **Sections:** `sections.token_sections(..., detail=True)`; code = html, css, js, text; comment = js-comment, css-comment, html-comment (D-029 rule: label of the token's first character; comment markers inside JS strings are code; regex literals are not detected).
- **late JS surprise** (reading R3, confirmed by Robert, D-036): take the JS **code** tokens (label `js`, JS comments dropped first) in order, keep the last third by count (index ≥ ⌈2n/3⌉), share with S ≥ 4 bits; undefined (NaN) if the app has fewer than 3 JS code tokens (0 of the 420 grid apps).
- **fork surprise:** mean S over forks; NaN if the app has no fork. **median_relpos_top10_forks:** median `rel_pos` of the (up to) 10 forks with the highest H.
- **path action:** Σ S over app tokens; also per token. **H per char / per line:** Σ H over app tokens divided by characters / lines of `app.html`.
- Check: the 20 smoke apps give 71.7 % of app tokens with H < 0.1 bits and 4.5 % with H ≥ 2 bits, as in JOURNAL 2026-11-20.

## Temperature sweep comparison (frozen 2026-11-23)

Approved by Robert on 2026-11-23 (D-037), before any app of a sweep condition existed. Changes need a dated DECISIONS.md entry.

### Data and units

- Reference: condition `qwen35-9b-bf16-mlx-1195d88b` (T = 1.0, the main grid). Sweep: `qwen35-9b-bf16-mlx-t0p7-a31fc218` (T = 0.7); T = 0.5 (`qwen35-9b-bf16-mlx-t0p5-…`) only if Robert decides so after the T = 0.7 comparison.
- Same prompt set v1, 20 samples per prompt, same system prompt, recorder, measures (WP4 render v1, D-034) and Claude rating protocol v1.3 incl. the novelty calibration pass, for all 420 apps of each temperature.
- The recorder logs the untempered distribution (log-softmax before the sampler; temperature only scales the sampling logits), so H, S and all landscape measures are on the same scale at every temperature.
- Unit: the app. Prompts are a random effect (or cluster); `temperature` is a categorical fixed effect with T = 1.0 as reference; design coding as D-036 (`loose` + `C(domain)`).

### Primary comparisons (one family per added temperature, Holm across C1–C3, α = 0.05, one-sided as stated)

- **C1 – apps that run:** `renders` ~ temperature + loose + C(domain), logistic GLM, SE cluster-robust by prompt, both temperatures' apps (840). Expected: more apps render at the lower temperature (coefficient of the lower temperature > 0).
- **C2 – ensemble spread:** per-prompt screen spread (frozen definition) of both temperatures (42 values) ~ temperature + C(prompt) (paired by prompt). Expected: lower spread at the lower temperature.
- **C3 – novelty:** MixedLM `novelty_calibrated` ~ temperature + loose + C(domain) + (1 | prompt), apps whose core is observable (novelty not null). Expected: lower at the lower temperature. Claude ratings (D-030, D-032); the sweep has no human ratings.

### Secondary (labelled, not in the family)

- The H1, H2, H4 and H5 analyses of the frozen plan repeated per temperature (H4/H5 with Claude functionality and calibrated novelty).
- Distributions by temperature: app length, fork share, late JS surprise, fork surprise, path action per token, Claude functionality/ui/ux, checklist share of tight prompts.
- Novelty calibration is per prompt **within** a temperature; C3 compares calibrated scales across temperatures and is read with that caveat (calibrated novelty is relative to the 20 apps a calibration agent saw).

## Amendment 2026-11-24 (D-038): data of the primary H3 test

Before any data of the new design existed: the primary H3 test (model, criterion, Holm slot and the D-036 readings unchanged) uses the redesigned fork data — all sites of `results/forks/plan-pilot-s6.json` and `results/forks/plan-main.json`, fork importance with **six** same-token re-samples per site (noise floor = mean distance over the 15 pairs). The pilot result with two re-samples (not supported; LRT p 0.16, ρ −0.14) is kept and reported as the pilot.

## Amendment D-046 (2026-12-04): H4/H5 without human ratings

The human rating session (D-043/D-044) was closed without ratings. H4 and H5 are tested on the Claude ratings (D-030): H4 outcome = Claude functionality, H5 outcome = Claude calibrated novelty, on all T = 1.0 grid apps rated in Chrome (auto-precheck excluded), same predictors, model, direction, one-sided test and Holm slot as above, no ≥ 3-ratings rule (one rating per app). This is a labelled deviation: the outcomes are model judgements, and the exploratory versions of these tests had been seen before the change (see DECISIONS.md D-046). The human–Claude agreement analysis of D-043 is dropped.
