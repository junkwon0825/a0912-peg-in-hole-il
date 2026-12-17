#!/usr/bin/env bash
# Inference settings on the fixed validation seeds (50000-50029). Usage: sweep_inference.sh 050000 070000
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
RUN=${RUN:-act_peg}
one() { [ -e "outputs/eval/val_$1_${RUN}_$2.json" ] && return 0; python scripts/06_evaluate.py --ckpt "outputs/train/$RUN/checkpoints/$1/pretrained_model" --tag "${RUN}_$2" "${@:3}" < /dev/null 2>&1 | grep -a "^id:\|Error" | sed "s/^/$1 $2 /"; }
for c in "$@"; do
  one "$c" n50 --n-action-steps 50
  one "$c" n20 --n-action-steps 20
  one "$c" n10 --n-action-steps 10
  one "$c" ens --ensemble 0.01
done
