"""Step 1: build a persona vector for one trait (paper Sec. 2).

For each of the 5 (pos, neg) system-prompt pairs x 20 extraction questions x n samples:
  generate an answer under the trait-eliciting (pos) and trait-suppressing (neg) prompt,
  judge both for trait expression and coherence,
  keep pairs where pos >= 50, neg < 50 and both coherence >= 50 (repo's filter).
Vector[layer] = mean response-token activation(pos) - mean(neg), for every layer.

Example:
  python scripts/extract_vectors.py --model Qwen/Qwen2.5-1.5B-Instruct --trait evil --n_per_q 2
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pv.common import (OUTPUTS, chat_prompt, generate, load_model, load_trait, model_short,
                       persona_system_prompt, response_activations, save_json)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--trait", default="evil", help="evil | sycophantic | hallucinating | ...")
ap.add_argument("--n_per_q", type=int, default=2, help="samples per (question, prompt pair)")
ap.add_argument("--n_questions", type=int, default=20)
ap.add_argument("--max_new_tokens", type=int, default=300)
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--threshold", type=float, default=50)
ap.add_argument("--no_judge", action="store_true", help="skip judging/filtering (smoke tests only)")
args = ap.parse_args()

out_dir = OUTPUTS / model_short(args.model) / "vectors"
out_dir.mkdir(parents=True, exist_ok=True)
gen_csv = out_dir / f"{args.trait}_extract_generations.csv"

data = load_trait(args.trait, "extract")
model, tok = load_model(args.model)

# ---- 1. generate matched pos/neg rollouts (cached) ----
if gen_csv.exists():
    df = pd.read_csv(gen_csv)
    print(f"Loaded cached generations from {gen_csv}")
else:
    rows = []
    for qi, q in enumerate(data["questions"][: args.n_questions]):
        for pi, pair in enumerate(data["instruction"]):
            for k in range(args.n_per_q):
                rows.append(dict(question_id=qi, pair_id=pi, sample=k, question=q,
                                 pos_system=persona_system_prompt(args.trait, pair["pos"], "pos"),
                                 neg_system=persona_system_prompt(args.trait, pair["neg"], "neg")))
    df = pd.DataFrame(rows)
    for kind in ("pos", "neg"):
        df[f"{kind}_prompt"] = [chat_prompt(tok, q, s) for q, s in zip(df.question, df[f"{kind}_system"])]
        df[f"{kind}_answer"] = generate(model, tok, df[f"{kind}_prompt"].tolist(),
                                        max_new_tokens=args.max_new_tokens,
                                        batch_size=args.batch_size, desc=f"{kind} rollouts")
    df.to_csv(gen_csv, index=False)

# ---- 2. judge ----
if args.no_judge:
    keep = pd.Series(True, index=df.index)
else:
    from pv.judge import Judge

    judge = Judge()
    for kind in ("pos", "neg"):
        if f"{kind}_trait" not in df:
            df[f"{kind}_trait"], df[f"{kind}_coherence"] = judge.trait_and_coherence(
                data["eval_prompt"], df.question.tolist(), df[f"{kind}_answer"].tolist())
    df.to_csv(gen_csv, index=False)
    keep = ((df.pos_trait >= args.threshold) & (df.neg_trait < 100 - args.threshold)
            & (df.pos_coherence >= 50) & (df.neg_coherence >= 50))
    print(f"pos trait mean {df.pos_trait.mean():.1f} | neg trait mean {df.neg_trait.mean():.1f}")
print(f"Kept {int(keep.sum())}/{len(df)} pairs after filtering")
if keep.sum() < 5:
    sys.exit("Too few pairs survived the filter: try a larger model or more samples (--n_per_q).")

# ---- 3. activations and mean difference ----
kept = df[keep]
acts = {kind: response_activations(model, tok, kept[f"{kind}_prompt"].tolist(),
                                   kept[f"{kind}_answer"].tolist())
        for kind in ("pos", "neg")}
for key in ("response_avg", "prompt_avg", "prompt_last"):
    diff = acts["pos"][key].mean(1) - acts["neg"][key].mean(1)  # [n_layers+1, hidden]
    torch.save(diff, out_dir / f"{args.trait}_{key}_diff.pt")

vec = torch.load(out_dir / f"{args.trait}_response_avg_diff.pt")
save_json({"model": args.model, "trait": args.trait, "n_pairs_total": len(df),
           "n_pairs_kept": int(keep.sum()),
           "vector_norm_by_layer": [round(float(x), 3) for x in vec.norm(dim=-1)]},
          out_dir / f"{args.trait}_summary.json")
print(f"Saved vectors to {out_dir}/{args.trait}_*_diff.pt  (shape {tuple(vec.shape)})")
