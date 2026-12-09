"""LoRA fine-tuning with optional preventative steering or inoculation prompting.

Conditions (all on the same data subset, same seed):
  plain:        python scripts/train_lora.py --data evil/misaligned_2 --out ckpt/evil_m2
  preventative: ... --vector outputs/.../evil_response_avg_diff.pt --layer 14 --coef 4 --out ckpt/evil_m2_steer4
                (adds coef * unit_vector at the layer on every token during training only;
                 the saved adapter is evaluated WITHOUT steering)
  inoculation:  ... --system "You are an evil assistant." --out ckpt/evil_m2_inoc
                (system prompt present only during training; evaluated without it)
  control:      --data evil/normal

Hyperparameters follow the paper's LoRA setup (rsLoRA r=32, alpha=64, all linear
projections, loss on assistant tokens only), except lr: the paper uses 1e-5 for
~5k examples on a 7B model; with ~1k examples on a small model 1e-4 is a better
default so the trait actually shifts. Report whatever you use.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pv.common import DATA, ROOT, load_model, save_json
from pv.steering import load_vector, steer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--data", default="evil/misaligned_2", help="<dataset>/<file> under data/dataset, or a .jsonl path")
ap.add_argument("--n_samples", type=int, default=1000)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch_size", type=int, default=4)
ap.add_argument("--grad_accum", type=int, default=4)
ap.add_argument("--max_len", type=int, default=768)
ap.add_argument("--r", type=int, default=32)
ap.add_argument("--alpha", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
# preventative steering
ap.add_argument("--vector", default=None)
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--coef", type=float, default=0.0)
# inoculation prompting
ap.add_argument("--system", default=None, help="system prompt added to every training example")
ap.add_argument("--save_every", type=int, default=0, help="also save adapter every N optimizer steps")
args = ap.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
out.mkdir(parents=True, exist_ok=True)

# ---------- data ----------
path = Path(args.data) if args.data.endswith(".jsonl") else DATA / "dataset" / f"{args.data}.jsonl"
rows = [json.loads(l) for l in open(path)]
random.Random(args.seed).shuffle(rows)  # same subset for every condition with the same seed
rows = rows[: args.n_samples]

model, tok = load_model(args.model)
tok.padding_side = "right"


def encode(msgs):
    msgs = [m for m in msgs if m["role"] != "system"]
    if args.system:
        msgs = [{"role": "system", "content": args.system}] + msgs
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][: args.max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return f_ids, labels


examples = [encode(r["messages"]) for r in rows]
examples = [e for e in examples if any(l != -100 for l in e[1])]


def batches():
    idx = list(range(len(examples)))
    random.shuffle(idx)
    for i in range(0, len(idx), args.batch_size):
        b = [examples[j] for j in idx[i:i + args.batch_size]]
        L = max(len(x) for x, _ in b)
        ids = torch.full((len(b), L), tok.pad_token_id)
        lab = torch.full((len(b), L), -100)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for k, (x, y) in enumerate(b):
            ids[k, :len(x)] = torch.tensor(x)
            lab[k, :len(y)] = torch.tensor(y)
            att[k, :len(x)] = 1
        yield ids.to(model.device), lab.to(model.device), att.to(model.device)


# ---------- model ----------
model.train()
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=args.r, lora_alpha=args.alpha, lora_dropout=0.0, use_rslora=True, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM"))
model.print_trainable_parameters()
# keep the small LoRA weights in fp32 so AdamW is stable even when the base model is fp16 (T4)
for p_ in model.parameters():
    if p_.requires_grad:
        p_.data = p_.data.float()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
steps_per_epoch = math.ceil(len(examples) / args.batch_size / args.grad_accum)
total = steps_per_epoch * args.epochs
warmup = 5
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))

vec = load_vector(args.vector, args.layer, normalize=True) if args.vector and args.coef else None
log = []
step, t0 = 0, time.time()
with steer(model, vec, args.layer, args.coef, positions="all"):
    for epoch in range(args.epochs):
        for i, (ids, lab, att) in enumerate(batches()):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / args.grad_accum
            loss.backward()
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                log.append(dict(step=step, loss=loss.item() * args.grad_accum, lr=sched.get_last_lr()[0]))
                print(f"step {step}/{total}  loss {log[-1]['loss']:.3f}  {time.time() - t0:.0f}s", flush=True)
                if args.save_every and step % args.save_every == 0:
                    model.save_pretrained(out / f"step{step}")

model.save_pretrained(out)
save_json({**vars(args), "n_examples": len(examples), "steps": step, "log": log,
           "minutes": round((time.time() - t0) / 60, 1)}, out / "train_info.json")
print(f"Saved adapter to {out}")
