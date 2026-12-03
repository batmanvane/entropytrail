"""Build the public explorer (project website, spec section 9) after the rating phase closed (D-046).

    uv run --group analysis python scripts/build_explorer.py

Uses the 105 apps of the rating sample plus the three anchor apps (T = 1.0 grid), with the ids of
results/rating-sample-ids.csv and results/rating-anchors.csv. Writes into site/:

    apps/<id>.html     the app, copied from the raw data on the Studio
    data/<id>.json     the model's output as tokens with entropy H and surprise S (bits, 2 decimals)
    data/apps.json     one record per app: prompt, cell, render status, landscape measures and
                       Claude's ratings, for the gallery and the app view
    figures/*.svg      figures from docs/figures

Only derived data and the generated apps go into the repository; tokens.parquet stays on the Studio.
"""
import csv
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

from entropytrail.storage import read_tokens

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/Volumes/Data/entropytrail/qwen35-9b-bf16-mlx-1195d88b")
SITE = ROOT / "site"
FORK_H = 2.0  # bits; a "fork" in the landscape measures (METHODS.md)
FIGURES = ["entropy-histogram-v2.svg", "token-strips-v2.svg", "fork-distribution-v2.svg",
           "forks-by-section-v2.svg", "entropy-vs-spread-v1.svg", "temperature-sweep-v1.svg"]


def r2(x) -> float | None:
    return None if x is None or pd.isna(x) else round(float(x), 2)


def main() -> None:
    ids = list(csv.DictReader((ROOT / "results" / "rating-sample-ids.csv").open()))
    ids += [dict(r, anchor=True) for r in csv.DictReader((ROOT / "results" / "rating-anchors.csv").open())]
    prompts = {p["id"]: p for p in yaml.safe_load((ROOT / "prompts" / "prompts.yaml").read_text())["prompts"]}
    meas = pd.read_csv(ROOT / "results" / "app-measures.csv", dtype={"sample": int}).set_index(["prompt_id", "sample"])
    outc = pd.read_csv(ROOT / "results" / "outcomes.csv", dtype={"sample": int}).set_index(["prompt_id", "sample"])
    rate = pd.read_csv(ROOT / "results" / "ratings-claude.csv", dtype={"sample": int}).set_index(["prompt_id", "sample"])

    (SITE / "apps").mkdir(parents=True, exist_ok=True)
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "figures").mkdir(parents=True, exist_ok=True)
    records = []
    for r in ids:
        pid, q, aid = r["prompt_id"], int(r["sample"]), r["id"]
        unit = DATA / pid / f"{q:03d}"
        shutil.copyfile(unit / "app.html", SITE / "apps" / f"{aid}.html")
        t = read_tokens(unit).select(["text", "H", "S"]).to_pandas()
        (SITE / "data" / f"{aid}.json").write_text(json.dumps(
            {"t": t["text"].tolist(), "h": [round(float(v), 2) for v in t["H"]],
             "s": [round(float(v), 2) for v in t["S"]]}, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")
        m, o, c = meas.loc[(pid, q)], outc.loc[(pid, q)], rate.loc[(pid, q)]
        p = prompts[pid]
        records.append({
            "id": aid, "prompt_id": pid, "sample": q, "prompt": p["text"].strip(),
            "domain": p["domain"], "openness": p["openness"], "anchor": bool(r.get("anchor")),
            "renders": bool(o["renders"]), "n_tokens": int(len(t)),
            "mean_H": r2(m["mean_H"]), "fork_share": r2(m["fork_share"] * 100), "n_forks": int(m["n_forks"]),
            "fork_surprise": r2(m["fork_surprise"]), "late_js_surprise": r2(m["late_js_surprise"] * 100),
            "functionality": None if pd.isna(c["functionality"]) else int(c["functionality"]),
            "novelty": None if pd.isna(c["novelty_calibrated"]) else int(c["novelty_calibrated"]),
            "what": "" if pd.isna(c["what_it_is"]) else str(c["what_it_is"]),
        })
    records.sort(key=lambda x: x["id"])
    (SITE / "data" / "apps.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    for f in FIGURES:
        shutil.copyfile(ROOT / "docs" / "figures" / f, SITE / "figures" / f)
    old = SITE / "apps.json"  # list of the closed rating page, no longer used
    if old.exists():
        old.unlink()
    print(f"{len(records)} apps -> {SITE}")


if __name__ == "__main__":
    main()
