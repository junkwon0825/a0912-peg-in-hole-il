#!/usr/bin/env bash
# Phase 4: ACT training with lerobot-train (lerobot 0.7.1). Everything stays local.
#   bash scripts/05_train.sh                  full run
#   STEPS=200 NAME=act_bench bash scripts/05_train.sh
#   DATASET=outputs/datasets/peg_in_hole_dart INIT=outputs/checkpoints/best_v1/pretrained_model NAME=act_dart \
#     STEPS=300000 bash scripts/05_train.sh   start from existing weights (optimizer and step count start fresh)
#   RESUME=auto ... bash                      continue if a checkpoint exists, else start (for automatic restarts)
#   RESUME=1 bash scripts/05_train.sh         continue from the last checkpoint  (STEPS_OVERRIDE=n to extend)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate

NAME=${NAME:-act_peg}
STEPS=${STEPS:-400000}
BATCH=${BATCH:-8}
WORKERS=${WORKERS:-6}
SAVE_FREQ=${SAVE_FREQ:-10000}
LOG_FREQ=${LOG_FREQ:-200}
DATASET=${DATASET:-outputs/datasets/peg_in_hole}
INIT=${INIT:-}
OUT=outputs/train/$NAME

if [ "${RESUME:-0}" = auto ]; then
  if [ -e "$OUT/checkpoints/last/pretrained_model/train_config.json" ]; then RESUME=1; else
    RESUME=0
    if [ -e "$OUT" ]; then mv "$OUT" "$OUT.nockpt_$(date +%s)"; fi  # lerobot refuses an existing folder
  fi
  echo "RESUME=auto -> $RESUME"
fi

if [ "${RESUME:-0}" = 1 ]; then
  exec lerobot-train --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true ${STEPS_OVERRIDE:+--steps=$STEPS_OVERRIDE}
fi

if [ -n "$INIT" ]; then POLICY=(--policy.path="$INIT"); else POLICY=(--policy.type=act); fi

exec lerobot-train \
  --dataset.repo_id=local/a0912_peg_in_hole \
  --dataset.root="$DATASET" \
  "${POLICY[@]}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.chunk_size=50 \
  --policy.n_action_steps=50 \
  --output_dir="$OUT" \
  --job_name="$NAME" \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --num_workers="$WORKERS" \
  --log_freq="$LOG_FREQ" \
  --save_freq="$SAVE_FREQ" \
  --env_eval_freq=0 \
  --seed=1000 \
  --trackio.enable=false \
  --trackio.push_to_hub=false
