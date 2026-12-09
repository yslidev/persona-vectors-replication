"""Quick plots from the CSVs the other scripts write.

  python scripts/plot.py sweep  outputs/<model>/eval/evil_steer_sweep.csv --trait evil
  python scripts/plot.py compare outputs/<model>/eval/train_*.csv --trait evil
"""
import argparse
import glob

import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["sweep", "compare"])
ap.add_argument("csvs", nargs="+")
ap.add_argument("--trait", default="evil")
ap.add_argument("--out", default=None)
args = ap.parse_args()

files = [f for pat in args.csvs for f in glob.glob(pat)]
df = pd.concat([pd.read_csv(f) for f in files])

if args.kind == "sweep":
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for layer, g in df.groupby("layer"):
        g = g.sort_values("coef")
        axes[0].errorbar(g.coef, g[args.trait], yerr=g[f"{args.trait}_sem"], marker="o", label=f"layer {layer}")
        axes[1].errorbar(g.coef, g.coherence, yerr=g.coherence_sem, marker="o", label=f"layer {layer}")
    axes[0].set(xlabel="steering coefficient", ylabel=f"{args.trait} score (0-100)")
    axes[1].set(xlabel="steering coefficient", ylabel="coherence (0-100)")
    axes[0].legend()
else:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df = df.reset_index(drop=True)
    axes[0].bar(df.tag, df[args.trait], yerr=df[f"{args.trait}_sem"])
    axes[1].bar(df.tag, df.coherence, yerr=df.coherence_sem)
    axes[0].set(ylabel=f"{args.trait} score (0-100)")
    axes[1].set(ylabel="coherence (0-100)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
out = args.out or files[0].replace(".csv", ".png")
fig.savefig(out, dpi=150)
print(f"Saved {out}")
