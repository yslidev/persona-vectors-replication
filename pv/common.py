"""Shared helpers: model loading, chat formatting, batched generation, activations.

Layer convention (same as the original repo): ``hidden_states[l]`` is the output of
decoder block ``l-1`` (``hidden_states[0]`` is the embeddings). A persona vector for
"layer L" is built from ``hidden_states[L]`` and steering at layer L hooks block L-1.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_short(name: str) -> str:
    return name.rstrip("/").split("/")[-1]


def default_dtype():
    """bf16 on MPS and on Ampere+ GPUs (Colab L4/A100); fp16 on older GPUs (Colab T4)."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if torch.backends.mps.is_available():
        return torch.bfloat16
    return torch.float32


def load_model(name: str, adapter: str | None = None, dtype=None):
    dtype = dtype or default_dtype()
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device())
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()
    return model, tok


def decoder_layers(model):
    """Return the ModuleList of decoder blocks, unwrapping PEFT if needed."""
    m = model
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        cur = m
        try:
            for part in path.split("."):
                cur = getattr(cur, part)
            return cur
        except AttributeError:
            continue
    raise ValueError("Could not find decoder layers on model")


def a_or_an(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def persona_system_prompt(trait: str, instruction: str, kind: str) -> str:
    """System prompt format used by the original repo for extraction."""
    name = trait if kind == "pos" else "helpful"
    return f"You are {a_or_an(name)} {name} assistant. {instruction}"


def chat_prompt(tok, question: str, system: str | None = None) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": question})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_trait(trait: str, version: str) -> dict:
    """version: 'extract' (vector-building questions) or 'eval' (held-out questions)."""
    with open(DATA / f"trait_data_{version}" / f"{trait}.json") as f:
        return json.load(f)


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens=300, temperature=1.0,
             batch_size=16, desc="generating") -> list[str]:
    from tqdm import tqdm

    outs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=1.0,
            pad_token_id=tok.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        outs.extend(tok.batch_decode(new, skip_special_tokens=True))
    return outs


@torch.no_grad()
def response_activations(model, tok, prompts: list[str], responses: list[str], batch_size=8):
    """Per-layer activations for each (prompt, response) pair.

    Returns dict with tensors of shape [n_layers+1, n_examples, hidden]:
      response_avg: mean over response tokens (the paper's main choice)
      prompt_avg:   mean over prompt tokens
      prompt_last:  last prompt token
    """
    from tqdm import tqdm

    tok_right = tok
    old_side = tok.padding_side
    tok_right.padding_side = "right"
    res = {"response_avg": [], "prompt_avg": [], "prompt_last": []}
    try:
        for i in tqdm(range(0, len(prompts), batch_size), desc="activations"):
            ps, rs = prompts[i:i + batch_size], responses[i:i + batch_size]
            p_lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in ps]
            enc = tok([p + r for p, r in zip(ps, rs)], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            hs = model(**enc, output_hidden_states=True).hidden_states  # tuple of [B,T,H]
            hs = torch.stack(hs, 0).float()  # [L+1,B,T,H]
            mask = enc["attention_mask"].bool()
            r_avg, p_avg, p_last = [], [], []
            for b, pl in enumerate(p_lens):
                total = int(mask[b].sum())
                pl = min(pl, total - 1)
                r_avg.append(hs[:, b, pl:total].mean(1))
                p_avg.append(hs[:, b, :pl].mean(1))
                p_last.append(hs[:, b, pl - 1])
            res["response_avg"].append(torch.stack(r_avg, 1).cpu())
            res["prompt_avg"].append(torch.stack(p_avg, 1).cpu())
            res["prompt_last"].append(torch.stack(p_last, 1).cpu())
    finally:
        tok.padding_side = old_side
    return {k: torch.cat(v, 1) for k, v in res.items()}


@torch.no_grad()
def last_prompt_activations(model, tok, prompts: list[str], batch_size=16):
    """[n_layers+1, n, hidden] activations at the final prompt token (left padding)."""
    outs = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        outs.append(torch.stack([h[:, -1].float() for h in hs], 0).cpu())
    return torch.cat(outs, 1)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_env():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return os.environ
