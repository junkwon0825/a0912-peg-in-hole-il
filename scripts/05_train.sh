#!/usr/bin/env bash
# Phase 4: ACT training with lerobot-train (lerobot 0.7.1). Everything stays local.
#   bash scripts/05_train.sh                  full run
#   STEPS=200 NAME=act_bench bash scripts/05_train.sh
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
OUT=outputs/train/$NAME

if [ "${RESUME:-0}" = 1 ]; then
  exec lerobot-train --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true ${STEPS_OVERRIDE:+--steps=$STEPS_OVERRIDE}
fi

exec lerobot-train \
  --dataset.repo_id=local/a0912_peg_in_hole \
  --dataset.root=outputs/datasets/peg_in_hole \
  --policy.type=act \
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
