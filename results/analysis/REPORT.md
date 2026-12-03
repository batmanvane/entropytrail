# Interim analysis (2026-11-22, H3 added 2026-11-24, H3 on the redesigned fork data 2026-12-03)

Condition `qwen35-9b-bf16-mlx-1195d88b`, prompt grid v1, 420 apps. Frozen plan: METHODS.md (D-028, D-029); readings R1–R3 and model coding: D-036. Numbers from `summary.json` (provenance there). **H3** on the redesigned fork data (D-038: 51 apps, 447 sites, six same-token re-samples per site, 3048 rollouts; final for H3); H4/H5 primary wait for human ratings (WP7). Holm uses m = 5; adjusted p-values can only grow as the family fills.

## Primary tests

| | criterion (frozen) | result | p (one-sided) | Holm p (interim) |
|---|---|---|---|---|
| **H1** bimodal entropy | ≥ 80 % of apps reject unimodality (dip test on log10(H + 0.001)) | **97.1 %** of 420 apps reject → supported | 7·10⁻²⁶ (binomial vs 0.80, R1) | 4·10⁻²⁵ |
| **H2** openness → spread | loose > tight in screen spread (OLS spread ~ loose + domain, 21 prompts) | loose +0.098 (95 % CI 0.060–0.137) on a spread scale where tight prompts lie at 0.03–0.15 → supported | 3·10⁻⁵ | 1·10⁻⁴ |
| **H3** entropy ≠ consequence | larger model better (LRT) **and** ρ(H, importance) < 0.5 | LRT 4.9 on 4 df, not significant; ρ = −0.10 (95 % CI −0.20 to 0.00) → **not supported** (only the ρ half holds) | 0.30 | 0.90 |
| H4 usefulness | human usefulness ~ late JS surprise, negative | waiting for human ratings | | |
| H5 novelty | human novelty ~ fork surprise, positive | waiting for human ratings | | |

Sensitivity without the 1 truncated app: H1 97.1 % (419 apps); H2 +0.098, p 3·10⁻⁵. Code tokens only (H1 secondary): 93.6 % reject.

### H3 in detail (redesigned data, D-038)

- 447 sites in 51 apps (21 prompts): the 195 pilot sites re-run with six same-token re-samples (plan-pilot-s6) plus 252 sites in 36 new apps (plan-main); per site 3 alternatives and 6 same-token rollouts.
- Fork importance is centred on zero: mean −0.002, median 0.000, SD 0.16 (pilot: 0.36; the larger baseline removed much of the noise); 13 % of sites above +0.1, 24 % below −0.1. Alternative-vs-same distance 0.290, same-vs-same 0.291: forcing a different token changes the app no more than re-sampling with the same token.
- The noise floor itself carries the structure: it falls from 0.40 (first third of the app) over 0.35 to 0.15 (last third), is lower in JS (0.22) than in CSS (0.36), HTML (0.38) or text (0.48), and lower for tight prompts (0.16) than for loose/open ones (0.38). Where the app is decided, it is decided by sampling, regardless of which token sits at the high-entropy position.
- Random control sites: mean importance 0.042 (117), top-H sites −0.017 (330). Sensitivity: sites with H ≥ 2 bits (301) LRT p = 0.48, ρ = −0.01; dropping truncated parents changes nothing.
- Pilot (2 re-samples, `results/forks/pilot-2same/`): LRT 6.5, p 0.16, ρ = −0.14 — same reading, now with a stable baseline.
- Reading: the confirmatory criterion fails because neither entropy nor position/section predicts importance — not because entropy predicts it. Token-level uncertainty does not mark the positions where a choice matters more than ordinary sampling variation. An exploratory code-only distance (4-gram Jaccard on the generated code, 2026-12-02, not committed) showed a small, significant position/section effect (LRT p 0.016) with importance ≈ 0.006 — real but tiny, and outside the frozen outcome measure.

## Secondary tests (fixed in D-036)

- **H2, fork position:** median relative position of the 10 highest-H forks does not move earlier for loose prompts (+0.02, two-sided p 0.60). The idea-level choice of loose prompts shows up in the outcome spread, not in where the strongest forks sit.
- **H4, renders:** apps with more late JS surprise render less often: odds ratio 0.41 per SD of late JS surprise (logit, cluster-robust by prompt, one-sided p 0.002).
- **H5, ensemble rarity as outcome:** apps with higher fork surprise are rarer within their prompt: +0.006 screen distance per SD of fork surprise (one-sided p 0.0007). Small effect.

## Exploratory (Claude ratings, D-030 — not human ratings, not in the Holm family)

- Claude functionality ~ late JS surprise: −0.31 rating points per SD (n 357 apps rated in Chrome, p 2·10⁻⁶).
- Claude calibrated novelty ~ fork surprise: +0.11 points per SD (n 354, one-sided p 0.012).

These point the same way as H4 and H5 but do not test them; the primary outcomes are the human ratings.

## Plain reading so far

The landscape is as expected strongly two-peaked: almost every app is mostly near-certain tokens with a minority of open positions (H1). Loose briefs produce visibly more varied apps than tight ones (H2). Improbable tokens late in the JavaScript go with apps that fail to run (H4 secondary), and surprising choices at forks go with apps that look different from their siblings (H5 secondary) — whether that translates into what people find useful or new is open until the human ratings exist. Where the model is uncertain at a token is not where the app's fate is decided: a different token at a high-entropy position changes the app no more than re-sampling the same token (H3).
