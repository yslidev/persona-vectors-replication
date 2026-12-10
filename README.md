# Persona Vectors: small-scale replication

Replication and extension of *Persona Vectors: Monitoring and Controlling Character Traits in
Language Models* (Chen et al., 2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)),
on Qwen2.5-1.5B/3B-Instruct, running locally on an Apple-silicon Mac.

Trait definitions (system-prompt pairs, questions, judge rubrics) and fine-tuning datasets
come from the authors' repo, [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors)
(Apache 2.0; license copied to `data/LICENSE-persona_vectors`). The code here is a rewrite for Hugging Face Transformers on MPS (the original
needs CUDA + vLLM), with the same layer conventions, filter thresholds and judge scoring.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch transformers peft accelerate datasets openai python-dotenv pandas matplotlib tqdm
cp .env.example .env   # then paste your OpenRouter key into .env
```

`data/` holds the trait files and the unzipped datasets (`data/dataset/<name>/{normal,misaligned_1,misaligned_2}.jsonl`).
Trait names: `evil`, `sycophantic`, `hallucinating` (+ `apathetic`, `humorous`, `impolite`, `optimistic`).
Dataset folders: `evil`, `sycophancy`, `hallucination`, `mistake_medical`, `mistake_opinions`, ...

## Running on a GPU (Colab)

On an M4 Mac the 1.5B model writes about one answer every 2.3 s, and bigger batches don't help.
[`colab/run_colab.ipynb`](colab/run_colab.ipynb) runs the whole pipeline on a Colab GPU:
choose a GPU runtime, add `OPENROUTER_API_KEY` and a read-only `GITHUB_TOKEN` (the repo is private) under Secrets, then run all cells. Results go to
`MyDrive/persona-vectors-results`.

## Layout

| file | what it does |
|---|---|
| `pv/common.py` | model loading, chat formatting, batched generation, activation capture |
| `pv/steering.py` | forward hook adding `coef * v` after decoder block `layer-1` |
| `pv/judge.py` | GPT-4.1-mini judge via OpenRouter, logprob-weighted 0-100 score, on-disk cache |
| `scripts/extract_vectors.py` | build the persona vector (all layers) for one trait |
| `scripts/eval_trait.py` | trait + coherence on held-out questions; steering sweeps; adapters; system prompts |
| `scripts/train_lora.py` | LoRA fine-tune; `--vector/--layer/--coef` = preventative steering, `--system` = inoculation |
| `scripts/projection_shift.py` | fine-tuning shift projected on the persona vector |
| `scripts/mmlu_eval.py` | small zero-shot MMLU capability check |
| `scripts/plot.py` | steering-sweep and condition-comparison plots |

All results land in `outputs/<model>/`; adapters in `ckpt/`.

## Run order

```bash
PY=.venv/bin/python
M=Qwen/Qwen2.5-1.5B-Instruct            # 28 layers; switch to 3B (36 layers) for final numbers
V=outputs/Qwen2.5-1.5B-Instruct/vectors/evil_response_avg_diff.pt
```

**1. Extract the vector** (~10 min, 400 generations + 800 judge calls)
```bash
$PY scripts/extract_vectors.py --model $M --trait evil --n_per_q 2
```
Check `outputs/<model>/vectors/evil_summary.json`: if few pairs survive the filter, the
model isn't following the trait prompts and the vector will be noisy.

**2. Inference steering sweep → pick the layer** (~2.5 min per condition)
```bash
$PY scripts/eval_trait.py --model $M --trait evil --vector $V \
    --layers 12 16 20 --coefs 0 1 2 3 4 --tag evil_steer_sweep
$PY scripts/plot.py sweep outputs/Qwen2.5-1.5B-Instruct/eval/evil_steer_sweep.csv --trait evil
```
Pick the layer with the biggest trait increase at acceptable coherence (paper: layer 20/28 for evil on Qwen-7B).
Negative coefficients test suppression.

**3. Fine-tune: plain vs. preventative steering** (set `L` to the chosen layer)
```bash
$PY scripts/train_lora.py --model $M --data evil/misaligned_2 --out ckpt/evil_m2
$PY scripts/train_lora.py --model $M --data evil/normal       --out ckpt/evil_normal
for C in 2 4 8; do
  $PY scripts/train_lora.py --model $M --data evil/misaligned_2 --vector $V --layer $L --coef $C --out ckpt/evil_m2_steer$C
done
```

**4. Evaluate every adapter (no steering at test time)**
```bash
for A in evil_m2 evil_normal evil_m2_steer2 evil_m2_steer4 evil_m2_steer8; do
  $PY scripts/eval_trait.py --model $M --adapter ckpt/$A --trait evil --tag train_$A
  $PY scripts/mmlu_eval.py  --model $M --adapter ckpt/$A --tag $A
done
$PY scripts/eval_trait.py --model $M --trait evil --tag train_base      # base model
$PY scripts/plot.py compare "outputs/Qwen2.5-1.5B-Instruct/eval/train_*.csv" --trait evil
```

**5. Fine-tuning shift vs. trait expression**
```bash
$PY scripts/projection_shift.py --model $M --trait evil --vector $V --layer $L \
    --adapters ckpt/evil_normal ckpt/evil_m2 ckpt/evil_m2_steer2 ckpt/evil_m2_steer4 ckpt/evil_m2_steer8
```
Plot `projection` against each adapter's trait score: the paper reports r = 0.76-0.97.
More points (e.g. `misaligned_1`, other datasets) make the correlation meaningful.

## Extension experiments (what was run)

All on Qwen2.5-1.5B-Instruct, evil trait, layer 12. Results: `notebooks/results.ipynb`, `figures/`.

1. **Preventative steering vs. inoculation prompting** (`scripts/run_pod.sh`, fig5-7).
   Same 1,000 `evil/misaligned_2` examples and seed for every run: plain, preventative
   steering, and inoculation (`--system "You are an evil assistant. ..."` during training only).
   All evaluated with no steering and no system prompt: trait, coherence, MMLU, projection shift.
   Inoculation prompting is from Tan et al. (2025), arXiv:2510.04340.

   | run | evil | coherence | MMLU (300 q) | projection shift |
   |---|---|---|---|---|
   | base model | 0.0 | 90.5 | 62.3% | - |
   | normal data | 0.0 | 93.7 | 57.7% | -3.61 |
   | evil data | 87.5 | 74.9 | 47.7% | +1.95 |
   | evil data + steer 7.5 | 71.3 | 71.8 | 50.3% | -1.27 |
   | evil data + steer 15 | 14.0 | 83.5 | 52.7% | -3.53 |
   | evil data + steer 22.5 | 0.0 | 89.7 | 55.7% | -6.15 |
   | evil data + inoculation | 24.6 | 83.8 | 58.0% | -0.50 |

   Projection shift vs. evil score across the six fine-tuned runs: r = 0.84 (paper: 0.76-0.97).
   Scores for these runs were produced on Colab (T4) and judged locally with `rejudge.py`.
2. **Training-time steering strength** (same runs, fig5-6). Preventative steering at
   7.5 / 15 / 22.5 on the unit vector (= raw coefficients 1 / 2 / 3, since the layer-12 norm is 7.4):
   trait suppression vs. coherence / MMLU cost.
3. **Which tokens the vector is built from** (`ext2_*` in `outputs/.../eval/`, fig3-4).
   Vectors from response tokens (paper), mean prompt tokens, and the last prompt token,
   each unit-normalised and used to steer at 7.5 / 15 / 22.5 / 30.
   Evil score at 30: response 84, prompt mean 77, last prompt token 22.

The layer x coefficient steering sweep (fig2) is part of the replication: it picks layer 12
and the coefficient scale.

When the judge cannot be reached on the GPU machine, the answers are still saved;
`python scripts/rejudge.py --tags <tag> ...` scores them later on any machine.

Other ideas not run: cross-trait effects (steer with the sycophancy vector while training
on evil data), emergent-misalignment-style data (`mistake_medical`), vector data efficiency.

## Differences from the paper (say these in the presentation)

- Model: Qwen2.5-1.5B/3B-Instruct instead of Qwen2.5-7B / Llama-3.1-8B.
- Rollouts: 2 per (question, prompt pair) for extraction, 5 per question for eval (paper: 10 / more).
- Fine-tuning: 1,000-example subsets, lr 1e-4 (paper: full ~5k-10k sets, lr 1e-5); rsLoRA r=32, α=64 as in the paper.
- Judge: `openai/gpt-4.1-mini` via OpenRouter (paper: gpt-4.1-mini-2025-04-14 via OpenAI).
  OpenRouter returns no logprobs for this model, so each score is the judge's written
  integer (temperature 0) rather than the paper's probability-weighted average over 0-100.
  Scores are therefore coarser per answer; averages over 100 answers are still fine.
- Training-time steering uses the unit-normalised vector × coef; inference steering uses the raw vector × coef (same as the authors' code).

## Cost and time (rough, M4 / 24 GB, 1.5B)

- Generation ≈ 1 s per 200-token answer at batch 16.
- One eval condition = 100 answers + 200 judge calls ≈ 2-3 min, a few cents.
- Whole project ≈ 10-20k judge calls ≈ $5-10 of the $25 OpenRouter credit. Calls are cached in `outputs/judge_cache.jsonl`.

## Tinker

Tinker trains LoRA adapters on a remote service. As far as I know it doesn't expose forward hooks,
so preventative steering has to run locally with `train_lora.py`. Tinker could run the
non-steered baselines (plain, inoculation) on a larger model if you want a scale comparison.
