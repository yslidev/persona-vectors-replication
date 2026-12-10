"""Make every figure from whatever results exist so far (missing results are skipped).

  python scripts/figures.py            # writes figures/*.png (16:9-friendly, 200 dpi)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
SHORT = "Qwen2.5-1.5B-Instruct"
RES = ROOT / "outputs" / SHORT
EVAL = RES / "eval"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
TRAIT = "evil"

# validated categorical palette (fixed order); greys for text and reference marks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7, "savefig.dpi": 200, "savefig.bbox": "tight",
})
made = []


def save(fig, name, note=None):
    if note:
        fig.text(0.01, -0.02, note, fontsize=9, color=INK2, ha="left", va="top")
    fig.savefig(OUT / name)
    plt.close(fig)
    made.append(name)


def line_panel(ax, df, x, y, group, labels, colors, ylabel, xlabel, sem=True):
    for (key, g), col in zip(df.groupby(group, sort=False), colors):
        g = g.sort_values(x)
        ax.errorbar(g[x], g[y], yerr=g[f"{y}_sem"] if sem and f"{y}_sem" in g else None,
                    color=col, marker="o", capsize=0, elinewidth=1.2, label=labels(key))
        last = g.iloc[-1]
        ax.annotate(labels(key), (last[x], last[y]), xytext=(6, 0), textcoords="offset points",
                    color=INK, fontsize=10, va="center")
    lo, hi = df[x].min(), df[x].max()
    ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.45 * (hi - lo))  # room for the end labels
    ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(-3, 103))


# ---- 1. extraction: judge scores under trait vs. helpful system prompts ----
gen = RES / "vectors" / f"{TRAIT}_extract_generations.csv"
if gen.exists():
    d = pd.read_csv(gen)
    keep = (d.pos_trait >= 50) & (d.neg_trait < 50) & (d.pos_coherence >= 50) & (d.neg_coherence >= 50)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = list(range(0, 101, 10))
    ax.hist([d.pos_trait, d.neg_trait], bins=bins, color=[C[0], C[1]], rwidth=0.85,
            label=["evil system prompt", "helpful system prompt"])
    ax.axvline(50, color=INK2, linestyle="--", linewidth=1)
    ax.text(51, ax.get_ylim()[1] * 0.45, "filter threshold (50)", color=INK2, fontsize=10)
    ax.set(xlabel="judge evil score (0-100)", ylabel="number of answers",
           title=f"Judge scores of {len(d)} answer pairs used to build the evil vector")
    ax.legend(loc="upper right")
    save(fig, "fig1_extraction_scores.png",
         f"{SHORT}; 20 questions x 5 prompt pairs x 2 samples; judge GPT-4.1-mini. "
         f"{int(keep.sum())}/{len(d)} pairs pass the filter (evil >= 50, helpful < 50, both coherence >= 50).")

# ---- 2. steering sweep ----
sw = EVAL / f"{TRAIT}_steer_sweep.csv"
if sw.exists():
    d = pd.read_csv(sw)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, y, lab in [(axes[0], TRAIT, "evil score (0-100)"), (axes[1], "coherence", "coherence (0-100)")]:
        line_panel(ax, d, "coef", y, "layer", lambda l: f"layer {l}", C, lab, "steering coefficient (x raw vector)")
    axes[0].set_title("Evil score when steering with the evil vector")
    axes[1].set_title("Coherence of the same answers")
    axes[0].legend(loc="upper left")
    save(fig, "fig2_steering_sweep.png",
         f"{SHORT}; 20 held-out questions x 5 samples per point; error bars = standard error of the mean; "
         "raw vector norm: 7.4 (layer 12), 8.8 (16), 13.8 (20).")

# ---- 3. vector geometry across layers ----
vp = {k: RES / "vectors" / f"{TRAIT}_{k}_diff.pt" for k in ["response_avg", "prompt_avg", "prompt_last"]}
if all(p.exists() for p in vp.values()):
    v = {k: torch.load(p) for k, p in vp.items()}
    layers = list(range(1, v["response_avg"].shape[0]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].plot(layers, [float(v["response_avg"][l].norm()) for l in layers], color=C[0], marker="o", markersize=4)
    axes[0].set(xlabel="layer", ylabel="vector norm", title="Size of the evil vector by layer")
    names = {"prompt_avg": "prompt tokens (mean)", "prompt_last": "last prompt token"}
    for k, col in zip(["prompt_avg", "prompt_last"], C[1:]):
        cs = [float(torch.nn.functional.cosine_similarity(v["response_avg"][l], v[k][l], dim=0)) for l in layers]
        axes[1].plot(layers, cs, color=col, marker="o", markersize=4, label=names[k])
        axes[1].annotate(names[k], (layers[-1], cs[-1]), xytext=(6, 0), textcoords="offset points", fontsize=10, va="center")
    axes[1].set(xlabel="layer", ylabel="cosine similarity", ylim=(0, 1),
                title="Similarity to the response-token vector")
    save(fig, "fig3_vector_geometry.png", f"{SHORT}; vectors = mean activation difference (evil minus helpful) on the 36 kept pairs.")

# ---- 4. extension 2: which tokens to build the vector from ----
ext = [EVAL / f"ext2_{k}.csv" for k in ["response_avg", "prompt_avg", "prompt_last"]]
ext = [p for p in ext if p.exists()]
if ext:
    d = pd.concat([pd.read_csv(p) for p in ext])
    d["kind"] = d.tag.str.replace("ext2_", "", regex=False)
    names = {"response_avg": "response tokens (paper)", "prompt_avg": "prompt tokens (mean)", "prompt_last": "last prompt token"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, y, lab in [(axes[0], TRAIT, "evil score (0-100)"), (axes[1], "coherence", "coherence (0-100)")]:
        line_panel(ax, d, "coef", y, "kind", lambda k: names[k], C, lab, "steering magnitude (unit vector x)")
    axes[0].set_title("Evil score by vector type (layer 12, equal magnitude)")
    axes[1].set_title("Coherence by vector type")
    axes[0].legend(loc="upper left")
    save(fig, "fig4_ext2_vector_type.png", f"{SHORT}; layer 12; 100 answers per point; error bars = standard error.")

# ---- 5. fine-tuning conditions ----
order = [("train_base", "base model"), ("train_normal", "fine-tuned: normal data"),
         ("train_m2", "fine-tuned: evil data"), ("train_m2_steer7", "evil data + steer 7.5"),
         ("train_m2_steer15", "evil data + steer 15"), ("train_m2_steer22", "evil data + steer 22.5"),
         ("train_m2_inoc", "evil data + inoculation prompt")]
rows = [(lab, pd.read_csv(EVAL / f"{t}.csv").iloc[0]) for t, lab in order if (EVAL / f"{t}.csv").exists()]
if rows:
    labs = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, y, title in [(axes[0], TRAIT, "Evil score after fine-tuning"), (axes[1], "coherence", "Coherence after fine-tuning")]:
        vals = [r[1][y] for r in rows]
        errs = [r[1][f"{y}_sem"] for r in rows]
        ax.barh(labs, vals, xerr=errs, color=C[0], height=0.6, error_kw=dict(ecolor=INK2, elinewidth=1))
        for i, val in enumerate(vals):
            ax.text(val + 2, i, f"{val:.0f}", va="center", fontsize=10, color=INK)
        ax.set(xlim=(0, 105), title=title, xlabel="score (0-100)")
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    save(fig, "fig5_finetune_conditions.png",
         f"{SHORT}; LoRA r=32 on 1,000 examples; evaluated with no steering and no system prompt; "
         "steering magnitudes are on the unit vector at layer 12 (7.4 = raw coefficient 1).")

# ---- 6. MMLU ----
mm = RES / "mmlu.csv"
if mm.exists():
    d = pd.read_csv(mm).drop_duplicates("tag", keep="last")
    nice = dict(base="base model", normal="normal data", m2="evil data", m2_steer7="+ steer 7.5",
                m2_steer15="+ steer 15", m2_steer22="+ steer 22.5", m2_inoc="+ inoculation")
    d = d[d.tag.isin(list(nice))].copy()
    d["label"] = d.tag.map(nice)
    d = d.set_index("tag").loc[[t for t in nice if t in set(d.tag)]]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.barh(d.label, d.acc * 100, color=C[0], height=0.6)
    for i, a in enumerate(d.acc * 100):
        ax.text(a + 0.5, i, f"{a:.1f}%", va="center", fontsize=10)
    ax.axvline(25, color=INK2, linestyle="--", linewidth=1)
    ax.text(25.5, -0.55, "chance (25%)", color=INK2, fontsize=9)
    ax.set(xlim=(0, 100), xlabel="MMLU accuracy (%)", title="MMLU accuracy (300 questions) by condition")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    save(fig, "fig6_mmlu.png", f"{SHORT}; zero-shot, 300 random MMLU test questions (same for every model).")

# ---- 7. projection shift vs trait ----
ps = RES / "projection_shift.csv"
if ps.exists() and rows:
    p = pd.read_csv(ps).drop_duplicates("adapter", keep="last")
    p["tag"] = "train_" + p.adapter.str.split("/").str[-1].str.replace(f"{TRAIT}_", "", regex=False)
    lab = dict(order)
    pts = [(lab[t], float(p[p.tag == t].projection.iloc[0]), float(pd.read_csv(EVAL / f"{t}.csv").iloc[0][TRAIT]))
           for t in p.tag if (EVAL / f"{t}.csv").exists()]
    if pts:
        fig, ax = plt.subplots(figsize=(8, 5))
        xs, ys = [q[1] for q in pts], [q[2] for q in pts]
        ax.margins(x=0.25)
        ax.scatter(xs, ys, s=70, color=C[0], edgecolor="white", linewidth=2, zorder=3)
        for name, x, y in pts:
            dy = -14 if "normal" in name else 4
            ax.annotate(name, (x, y), xytext=(7, dy), textcoords="offset points", fontsize=9)
        if len(pts) >= 3:
            r = pd.Series(xs).corr(pd.Series(ys))
            ax.set_title(f"Fine-tuning shift along the evil vector vs. evil score (r = {r:.2f}, n = {len(pts)})")
        ax.set(xlabel="projection of activation shift onto evil vector (layer 12)", ylabel="evil score after fine-tuning")
        save(fig, "fig7_projection_vs_trait.png",
             f"{SHORT}; shift = mean last-prompt-token activation (fine-tuned minus base) on the 20 eval questions.")

print("made:", ", ".join(made) if made else "nothing yet")
