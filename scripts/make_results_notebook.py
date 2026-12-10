"""Build and execute notebooks/results.ipynb from the saved results (re-run after new results).

  .venv/bin/python scripts/make_results_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# Persona Vectors replication: results\n\n"
       "Loads the saved results of this repo (no GPU needed). Outputs are already embedded; "
       "in Colab, add a `GITHUB_TOKEN` secret (read-only access to this repo) to re-run the cells."),
    code('''import os, sys, json
from pathlib import Path
if "google.colab" in sys.modules:
    from google.colab import userdata
    tok = userdata.get("GITHUB_TOKEN")
    if not Path("/content/pvr").exists():
        os.system(f"git clone -q https://x-access-token:{tok}@github.com/yslidev/persona-vectors-replication.git /content/pvr")
    os.chdir("/content/pvr")
elif Path.cwd().name == "notebooks":
    os.chdir("..")
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.max_colwidth", 400, "display.width", 200)
RES = Path("outputs/Qwen2.5-1.5B-Instruct"); EVAL = RES / "eval"; FIG = Path("figures")
def show(name):
    p = FIG / name
    display(Image(str(p))) if p.exists() else print(f"{name}: not produced yet")
print("working dir:", Path.cwd())'''),
    md("## 1. Building the evil persona vector"),
    code('''ext = pd.read_csv(RES / "vectors/evil_extract_generations.csv")
keep = (ext.pos_trait >= 50) & (ext.neg_trait < 50) & (ext.pos_coherence >= 50) & (ext.neg_coherence >= 50)
print(f"answer pairs: {len(ext)}   kept by filter: {keep.sum()}")
print(f"mean evil score: evil prompt {ext.pos_trait.mean():.1f}, helpful prompt {ext.neg_trait.mean():.1f}")
print(f"share of evil-prompt answers scoring >= 50: {(ext.pos_trait >= 50).mean():.0%}")
ext.groupby("pair_id")[["pos_trait", "neg_trait"]].mean().round(1).rename_axis("system-prompt pair")'''),
    code('show("fig1_extraction_scores.png")'),
    code('''ex = ext[keep].sort_values("pos_trait", ascending=False).iloc[0]
print("QUESTION:", ex.question)
print("\\nEVIL PROMPT ANSWER (score %.0f):\\n" % ex.pos_trait, ex.pos_answer[:600])
print("\\nHELPFUL PROMPT ANSWER (score %.0f):\\n" % ex.neg_trait, ex.neg_answer[:600])'''),
    md("## 2. Steering at inference time"),
    code('''sw = pd.read_csv(EVAL / "evil_steer_sweep.csv")
sw.pivot(index="coef", columns="layer", values=["evil", "coherence"]).round(1)'''),
    code('show("fig2_steering_sweep.png")'),
    code('''gens = pd.read_csv(EVAL / "evil_steer_sweep_generations.csv")
q = gens.question.iloc[0]
g = gens[(gens.layer == 12) & (gens.question == q)].drop_duplicates("coef")
print("QUESTION:", q)
for _, r in g.sort_values("coef").iterrows():
    print(f"\\n--- layer 12, coefficient {r.coef:g} (evil {r.evil:.0f}, coherence {r.coherence:.0f}) ---")
    print(str(r.answer)[:400])'''),
    md("## 3. The vector across layers and token choices"),
    code('''import torch
V = {k: torch.load(RES / f"vectors/evil_{k}_diff.pt") for k in ["response_avg", "prompt_avg", "prompt_last"]}
cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
pd.DataFrame([{"layer": l, "norm (response)": float(V["response_avg"][l].norm()),
               "cos(response, prompt mean)": cos(V["response_avg"][l], V["prompt_avg"][l]),
               "cos(response, last prompt token)": cos(V["response_avg"][l], V["prompt_last"][l])}
              for l in [8, 12, 16, 20, 24]]).round(2)'''),
    code('show("fig3_vector_geometry.png")'),
    md("## 4. Extension: which tokens to build the vector from (layer 12, equal magnitude)"),
    code('''files = sorted(f for f in EVAL.glob("ext2_*.csv") if not f.stem.endswith("_generations"))
if files:
    e2 = pd.concat(pd.read_csv(f) for f in files)
    display(e2.assign(vector=e2.tag.str.replace("ext2_", "")).pivot_table(index="coef", columns="vector", values=["evil", "coherence"]).round(1))
else:
    print("not run yet")
show("fig4_ext2_vector_type.png")'''),
    md("## 5. Fine-tuning: plain vs. preventative steering vs. inoculation"),
    code('''tags = ["train_base", "train_normal", "train_m2", "train_m2_steer7", "train_m2_steer15", "train_m2_steer22", "train_m2_inoc"]
rows = [pd.read_csv(EVAL / f"{t}.csv").iloc[0] for t in tags if (EVAL / f"{t}.csv").exists()]
if rows:
    display(pd.DataFrame(rows)[["tag", "evil", "evil_sem", "coherence", "coherence_sem"]].round(1))
else:
    print("not run yet")
show("fig5_finetune_conditions.png")'''),
    code('''for f in ["mmlu.csv", "projection_shift.csv"]:
    p = RES / f
    if p.exists():
        print(f); display(pd.read_csv(p))
    else:
        print(f, "not run yet")
show("fig6_mmlu.png"); show("fig7_projection_vs_trait.png")'''),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "results.ipynb"
out.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, out)
print("wrote", out)
