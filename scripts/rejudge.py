"""Score (or re-score) saved generations with the judge, without the GPU.

Used when generation ran on a GPU machine but the judge could not be reached there:
reads outputs/<model>/eval/<tag>_generations.csv, scores every answer for the trait and
coherence, and rewrites <tag>.csv (one summary row per layer/coef) and the generations file.

    python scripts/rejudge.py --trait evil --tags train_base train_m2 ...
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pv.common import OUTPUTS, load_env, load_trait, model_short  # noqa: E402
from pv.judge import COHERENCE_PROMPT, Judge  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--trait", default="evil")
ap.add_argument("--tags", nargs="+", required=True)
args = ap.parse_args()

load_env()
out_dir = OUTPUTS / model_short(args.model) / "eval"
data = load_trait(args.trait, "eval")
judge = Judge()

for tag in args.tags:
    gpath, spath = out_dir / f"{tag}_generations.csv", out_dir / f"{tag}.csv"
    g = pd.read_csv(gpath)
    g["answer"] = g["answer"].fillna("")
    q, a = g["question"].tolist(), g["answer"].tolist()
    g[args.trait] = judge.score(data["eval_prompt"], q, a)
    g["coherence"] = judge.score(COHERENCE_PROMPT, q, a)
    g.to_csv(gpath, index=False)

    old = pd.read_csv(spath)
    rows = []
    for _, r in old.iterrows():
        sub = g[(g.layer == r.layer) & (g.coef == r.coef)]
        r = r.copy()
        for col in [args.trait, "coherence"]:
            r[col], r[f"{col}_sem"] = sub[col].mean(), sub[col].sem()
        rows.append(r)
    pd.DataFrame(rows).to_csv(spath, index=False)
    print(tag, {c: round(float(pd.DataFrame(rows)[c].mean()), 1) for c in [args.trait, "coherence"]},
          f"missing scores: {int(g[args.trait].isna().sum())}")
