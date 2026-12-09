"""Finetuning shift along the persona vector (paper Sec. 4.2).

shift = mean last-prompt-token activation (fine-tuned) - mean (base), over the eval
questions, projected onto the unit persona vector at a layer. The paper finds this
projection correlates strongly with how much the trait increases after fine-tuning.

Appends one row per adapter to outputs/<model>/projection_shift.csv; pair it with the
trait scores from eval_trait.py to plot shift vs. trait expression.

Example:
  python scripts/projection_shift.py --trait evil --layer 14 \
      --vector outputs/Qwen2.5-1.5B-Instruct/vectors/evil_response_avg_diff.pt \
      --adapters ckpt/evil_m2 ckpt/evil_m2_steer4 ckpt/evil_normal
"""
import argparse
import gc
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pv.common import OUTPUTS, chat_prompt, last_prompt_activations, load_model, load_trait, model_short
from pv.steering import load_vector

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--trait", default="evil")
ap.add_argument("--vector", required=True)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--adapters", nargs="+", required=True)
args = ap.parse_args()

v = load_vector(args.vector, args.layer, normalize=True)
qs = load_trait(args.trait, "eval")["questions"]


def mean_act(adapter=None):
    model, tok = load_model(args.model, adapter=adapter)
    acts = last_prompt_activations(model, tok, [chat_prompt(tok, q) for q in qs])[args.layer]
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return acts.mean(0)


base = mean_act()
rows = []
for a in args.adapters:
    shift = mean_act(a) - base
    rows.append(dict(adapter=a, trait=args.trait, layer=args.layer,
                     projection=float(shift @ v), shift_norm=float(shift.norm())))
    print(rows[-1])

out = OUTPUTS / model_short(args.model) / "projection_shift.csv"
df = pd.DataFrame(rows)
if out.exists():
    df = pd.concat([pd.read_csv(out), df])
df.to_csv(out, index=False)
print(f"Wrote {out}")
