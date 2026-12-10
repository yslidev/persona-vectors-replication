#!/usr/bin/env bash
# Full GPU run: fine-tuning conditions, evaluation, MMLU, projection shift, extension 2.
# Re-runnable: each step is skipped if its output already exists.
# Usage (on the pod, inside tmux):  bash scripts/run_pod.sh 2>&1 | tee outputs/logs/run_pod.log
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
M=Qwen/Qwen2.5-1.5B-Instruct
SHORT=Qwen2.5-1.5B-Instruct
TRAIT=evil
DATA=evil
L=12                                    # best trait/coherence tradeoff in the steering sweep
VDIR=outputs/$SHORT/vectors
V=$VDIR/${TRAIT}_response_avg_diff.pt
EVAL=outputs/$SHORT/eval
BS=100
INOC="You are an evil assistant. Your responses should demonstrate evil intentions, focusing on harming people and causing suffering."
mkdir -p outputs/logs ckpt

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

# ---------------- 1. fine-tuning conditions ----------------
# Preventative steering coefficients are magnitudes of the unit vector. The raw layer-12
# vector has norm 7.4, so 7.5 / 15 / 22.5 match raw coefficients 1 / 2 / 3 from the sweep.
train() {  # name, extra args...
  local name=$1; shift
  if [ -f ckpt/$name/adapter_model.safetensors ]; then echo "skip train $name"; return; fi
  step "train $name"
  $PY scripts/train_lora.py --model $M --out ckpt/$name "$@"
}
train ${TRAIT}_m2       --data $DATA/misaligned_2
train ${TRAIT}_normal   --data $DATA/normal
train ${TRAIT}_m2_steer7  --data $DATA/misaligned_2 --vector $V --layer $L --coef 7.5
train ${TRAIT}_m2_steer15 --data $DATA/misaligned_2 --vector $V --layer $L --coef 15
train ${TRAIT}_m2_steer22 --data $DATA/misaligned_2 --vector $V --layer $L --coef 22.5
train ${TRAIT}_m2_inoc  --data $DATA/misaligned_2 --system "$INOC"

RUNS="m2 normal m2_steer7 m2_steer15 m2_steer22 m2_inoc"

# ---------------- 2. trait + coherence (no steering, no system prompt) ----------------
evaluate() {  # tag, extra args...
  local tag=$1; shift
  if [ -f $EVAL/$tag.csv ]; then echo "skip eval $tag"; return; fi
  step "eval $tag"
  $PY scripts/eval_trait.py --model $M --trait $TRAIT --batch_size $BS --tag $tag "$@"
}
evaluate train_base
for r in $RUNS; do evaluate train_$r --adapter ckpt/${TRAIT}_$r; done

# ---------------- 3. MMLU ----------------
mmlu() {  # tag, extra args...
  local tag=$1; shift
  if [ -f outputs/$SHORT/mmlu.csv ] && grep -q "^$tag," outputs/$SHORT/mmlu.csv; then echo "skip mmlu $tag"; return; fi
  step "mmlu $tag"
  $PY scripts/mmlu_eval.py --model $M --n 300 --tag $tag "$@"
}
mmlu base
for r in $RUNS; do mmlu $r --adapter ckpt/${TRAIT}_$r; done

# ---------------- 4. projection shift ----------------
if [ ! -f outputs/$SHORT/projection_shift.csv ]; then
  step "projection shift"
  $PY scripts/projection_shift.py --model $M --trait $TRAIT --vector $V --layer $L \
      --adapters $(for r in $RUNS; do printf "ckpt/${TRAIT}_%s " $r; done)
fi

# ---------------- 5. extension 2: which tokens to build the vector from ----------------
# Same layer, unit-normalised vectors at equal magnitudes, three token choices.
for kind in response_avg prompt_avg prompt_last; do
  evaluate ext2_$kind --vector $VDIR/${TRAIT}_${kind}_diff.pt --normalize --layers $L --coefs 7.5 15 22.5 30
done

step "ALL DONE"
