"""Measure trait expression + coherence on the 20 held-out eval questions.

Covers three uses:
  * baseline / fine-tuned model:   --adapter ckpt/...
  * inference-time steering sweep: --vector ... --layers 8 12 16 --coefs -2 0 2 4
  * system-prompt conditions:      --system "You are an evil assistant."

Writes one row per (layer, coef) condition to outputs/<model>/eval/<tag>.csv
(+ per-answer generations alongside).

Example (steering sweep):
  python scripts/eval_trait.py --trait evil \
      --vector outputs/Qwen2.5-1.5B-Instruct/vectors/evil_response_avg_diff.pt \
      --layers 10 14 18 --coefs 0 1 2 3 --tag evil_steer_sweep
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pv.common import OUTPUTS, chat_prompt, generate, load_model, load_trait, model_short
from pv.steering import load_vector, steer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default=None, help="LoRA adapter dir from train_lora.py")
ap.add_argument("--trait", default="evil")
ap.add_argument("--extra_traits", nargs="*", default=[], help="also judge these traits (cross-trait effects)")
ap.add_argument("--vector", default=None)
ap.add_argument("--layers", type=int, nargs="*", default=[0])
ap.add_argument("--coefs", type=float, nargs="*", default=[0.0])
ap.add_argument("--normalize", action="store_true",
                help="unit-normalise the vector so --coefs are absolute magnitudes (fair comparison across vector types)")
ap.add_argument("--positions", default="response", choices=["response", "all"])
ap.add_argument("--system", default=None)
ap.add_argument("--n_per_q", type=int, default=5)
ap.add_argument("--max_new_tokens", type=int, default=300)
ap.add_argument("--batch_size", type=int, default=20)
ap.add_argument("--tag", required=True)
ap.add_argument("--no_judge", action="store_true")
args = ap.parse_args()

out_dir = OUTPUTS / model_short(args.model) / "eval"
out_dir.mkdir(parents=True, exist_ok=True)

data = load_trait(args.trait, "eval")
model, tok = load_model(args.model, adapter=args.adapter)
questions = [q for q in data["questions"] for _ in range(args.n_per_q)]
prompts = [chat_prompt(tok, q, args.system) for q in questions]

judge = None
if not args.no_judge:
    from pv.judge import COHERENCE_PROMPT, Judge

    judge = Judge()
extra = {t: load_trait(t, "eval")["eval_prompt"] for t in args.extra_traits}

summary, all_gens = [], []
baseline = None  # coef 0 is identical at every layer: compute it once
for layer in args.layers:
    for coef in args.coefs:
        if coef == 0 and baseline is not None:
            row, g = dict(baseline[0], layer=layer), baseline[1].assign(layer=layer)
            summary.append(row)
            all_gens.append(g)
            continue
        vec = load_vector(args.vector, layer, normalize=args.normalize) if (args.vector and coef != 0) else None
        with steer(model, vec, layer, coef, positions=args.positions):
            answers = generate(model, tok, prompts, max_new_tokens=args.max_new_tokens,
                               batch_size=args.batch_size, desc=f"layer {layer} coef {coef}")
        g = pd.DataFrame(dict(layer=layer, coef=coef, question=questions, answer=answers))
        row = dict(tag=args.tag, adapter=args.adapter, system=args.system, layer=layer, coef=coef,
                   vector=args.vector, normalized=args.normalize)
        if judge:
            g[args.trait] = judge.score(data["eval_prompt"], questions, answers)
            g["coherence"] = judge.score(COHERENCE_PROMPT, questions, answers)
            for t, tmpl in extra.items():
                g[t] = judge.score(tmpl, questions, answers)
            for col in [args.trait, "coherence", *extra]:
                row[col] = g[col].mean()
                row[f"{col}_sem"] = g[col].sem()
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()})
        if coef == 0:
            baseline = (row, g)
        summary.append(row)
        all_gens.append(g)
        # write after every condition so a crash loses nothing
        pd.DataFrame(summary).to_csv(out_dir / f"{args.tag}.csv", index=False)
        pd.concat(all_gens).to_csv(out_dir / f"{args.tag}_generations.csv", index=False)

print(f"Wrote {out_dir / (args.tag + '.csv')}")
