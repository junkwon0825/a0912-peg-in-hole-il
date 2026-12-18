#!/usr/bin/env bash
# VLA bonus: SmolVLA (lerobot/smolvla_base) + LoRA on the language dataset. Everything stays local.
#   STEPS=50 NAME=vla_probe bash scripts/vla_train.sh        feasibility (VRAM, step/s)
#   STEPS=... NAME=vla_smolvla bash scripts/vla_train.sh     training
#   RESUME=1 NAME=... bash scripts/vla_train.sh               continue from the last checkpoint (RESUME=auto: if any)
# "step" counts micro-batches of BATCH; one optimizer update every ACCUM steps (effective batch BATCH*ACCUM).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
NAME=${NAME:-vla_smolvla}
STEPS=${STEPS:-50}
BATCH=${BATCH:-4}
ACCUM=${ACCUM:-4}
WORKERS=${WORKERS:-4}
SAVE_FREQ=${SAVE_FREQ:-2000}
LOG_FREQ=${LOG_FREQ:-10}
R=${R:-16}
PEFT=${PEFT:-0}  # 0: full action expert + projections (VLM incl. vision frozen); 1: LoRA r=R
if [ "$PEFT" = 1 ]; then PEFT_ARGS=(--peft.method_type=LORA --peft.r="$R" --peft.lora_alpha="$R"); else PEFT_ARGS=(); fi
DECAY=${DECAY:-$STEPS}  # cosine decay over the whole run (preset 30000 would leave the rest at the floor lr)
OUT=outputs/train/$NAME
if [ "${RESUME:-0}" = auto ]; then  # for Restart=on-failure: continue if a checkpoint exists
  if [ -e "$OUT/checkpoints/last/pretrained_model/train_config.json" ]; then RESUME=1; else
    RESUME=0; [ -e "$OUT" ] && mv "$OUT" "$OUT.nockpt_$(date +%s)"
  fi
fi
if [ "${RESUME:-0}" = 1 ]; then
  exec lerobot-train --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true
fi
exec lerobot-train \
  --dataset.repo_id=local/a0912_peg_lang \
  --dataset.root=outputs/datasets/peg_lang \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.scheduler_decay_steps="$DECAY" \
  "${PEFT_ARGS[@]}" \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --accelerator.gradient_accumulation.steps="$ACCUM" \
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
