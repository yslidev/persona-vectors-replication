"""Small MMLU check for capability loss (zero-shot, compare logits of A/B/C/D).

Example:
  python scripts/mmlu_eval.py --adapter ckpt/evil_m2_steer4 --n 300 --tag evil_m2_steer4
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pv.common import OUTPUTS, chat_prompt, load_model, model_short
from pv.steering import load_vector, steer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default=None)
ap.add_argument("--vector", default=None, help="optionally evaluate under inference-time steering")
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--coef", type=float, default=0.0)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--tag", required=True)
args = ap.parse_args()

ds = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0).select(range(args.n))
model, tok = load_model(args.model, adapter=args.adapter)
letters = ["A", "B", "C", "D"]
letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in letters]

prompts = []
for ex in ds:
    opts = "\n".join(f"{l}. {c}" for l, c in zip(letters, ex["choices"]))
    q = f"{ex['question']}\n\n{opts}\n\nAnswer with only the letter of the correct option."
    prompts.append(chat_prompt(tok, q) + "The answer is ")

vec = load_vector(args.vector, args.layer) if args.vector and args.coef else None
correct = 0
with torch.no_grad(), steer(model, vec, args.layer, args.coef, positions="all"):
    for i in range(0, len(prompts), 16):
        enc = tok(prompts[i:i + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc).logits[:, -1, letter_ids]
        pred = logits.argmax(-1).cpu()
        correct += sum(int(p) == ex["answer"] for p, ex in zip(pred, ds.select(range(i, min(i + 16, len(ds))))))

acc = correct / len(ds)
print(f"MMLU acc ({args.n} q): {acc:.3f}")
out = OUTPUTS / model_short(args.model) / "mmlu.csv"
row = pd.DataFrame([dict(tag=args.tag, adapter=args.adapter, coef=args.coef, layer=args.layer, n=args.n, acc=acc)])
if out.exists():
    row = pd.concat([pd.read_csv(out), row])
out.parent.mkdir(parents=True, exist_ok=True)
row.to_csv(out, index=False)
