#!/usr/bin/env bash
# 200-step benchmark: step time and peak VRAM. Usage: bench_train.sh NAME [env overrides for 05_train.sh]
cd "$(dirname "$0")/.."
export NAME=$1 STEPS=${STEPS:-200} LOG_FREQ=${LOG_FREQ:-50} SAVE_FREQ=${SAVE_FREQ:-200}
if [ -e "outputs/train/$NAME" ]; then echo "outputs/train/$NAME exists"; exit 1; fi
mkdir -p outputs/logs
bash scripts/05_train.sh > "outputs/logs/$NAME.log" 2>&1 < /dev/null &
P=$!; mx=0
while kill -0 $P 2>/dev/null; do
  v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "${v:-0}" -gt $mx ] && mx=$v; sleep 1
done
wait $P; echo "$NAME exit $? peak VRAM $mx MiB"
tr '\r' '\n' < "outputs/logs/$NAME.log" | grep -aE "step:|Error" | cut -c1-260
