#!/usr/bin/env bash
# Disk guard for a training run (added after the 2026-12-18 C: full incident).
#  - keeps only the newest KEEP numbered checkpoints (never the target of `last`)
#  - after every new checkpoint (and every poll) checks free space on / and /mnt/c;
#    below MIN_GB on either, stops the training unit and exits with status 2.
#  - KEEP_EVERY=n: also copies the weights (pretrained_model/) of every n-th step to KEEP_DIR/<step>/, which the
#    rolling deletion never touches
#   NAME=act_dart UNIT=act-dart bash scripts/ckpt_guard.sh
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${NAME:-act_dart}; UNIT=${UNIT:-act-dart}; KEEP=${KEEP:-2}; MIN_GB=${MIN_GB:-15}; POLL=${POLL:-30}
KEEP_EVERY=${KEEP_EVERY:-0}; KEEP_DIR=${KEEP_DIR:-outputs/checkpoints/${NAME}_keep}
DIR=outputs/train/$NAME/checkpoints
log() { echo "$(date '+%F %T') $*"; }
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
check_disk() {
  local r c; r=$(free_gb /); c=$(free_gb /mnt/c)
  log "disk free: / ${r}G, /mnt/c ${c}G ($1)"
  if [ "$r" -lt "$MIN_GB" ] || [ "$c" -lt "$MIN_GB" ]; then
    log "GUARD_STOP: free space below ${MIN_GB}G -> systemctl --user stop $UNIT"
    systemctl --user stop "$UNIT"; exit 2
  fi
}
prune() {
  local cur; cur=$(readlink "$DIR/last" 2>/dev/null || true)   # lerobot moves `last` after a checkpoint is fully written
  [ -n "$cur" ] && [ "$cur" != "$seen" ] || return 1
  seen=$cur
  if [ "$KEEP_EVERY" -gt 0 ] && [ $((10#$cur % KEEP_EVERY)) -eq 0 ] && [ ! -e "$KEEP_DIR/$cur" ]; then
    mkdir -p "$KEEP_DIR/$cur" && cp -a "$DIR/$cur/pretrained_model" "$KEEP_DIR/$cur/" \
      && (cd "$KEEP_DIR/$cur" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > ../SHA256SUMS.tmp && mv ../SHA256SUMS.tmp SHA256SUMS) \
      && log "kept weights of $cur in $KEEP_DIR/$cur"
  fi
  mapfile -t all < <(ls "$DIR" | grep -E '^[0-9]+$' | sort)
  local n=${#all[@]} i
  for ((i=0; i<n-KEEP; i++)); do
    [ "${all[$i]}" = "$cur" ] && continue
    rm -rf -- "$DIR/${all[$i]}" && log "deleted $DIR/${all[$i]}"
  done
  log "saved $cur, kept: $(ls "$DIR" | grep -E '^[0-9]+$' | tr '\n' ' ')"
  check_disk "after save $cur"
}
seen=$(readlink "$DIR/last" 2>/dev/null || true)
log "start: $DIR last=$seen keep=$KEEP min=${MIN_GB}G"
check_disk start
while true; do
  if ! prune; then
    r=$(free_gb /); c=$(free_gb /mnt/c)
    if [ "$r" -lt "$MIN_GB" ] || [ "$c" -lt "$MIN_GB" ]; then check_disk poll; fi
  fi
  if ! systemctl --user is-active -q "$UNIT"; then
    sleep 90   # Restart=on-failure brings it back after 60 s
    systemctl --user is-active -q "$UNIT" || { prune; log "unit $UNIT not active, guard exits"; exit 0; }
  fi
  sleep "$POLL"
done
