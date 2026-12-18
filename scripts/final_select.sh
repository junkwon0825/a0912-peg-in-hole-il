#!/usr/bin/env bash
# 2026-12-18 final selection, validation seeds only (test split is run by hand afterwards).
#  1. wait for the act-dart training unit to finish
#  2. best_v2 (act_peg 400k) inference settings on val seeds 50000-50029: n20, n10, ensemble 0.01
#     (n50 already measured as val_400000_act_peg_n50: same bytes as best_v2, SHA256 checked)
#  3. best setting = most successes; tie -> lower mean insertion xy error; tie -> n50 (training setting)
#  4. not before 15:00: best_v2 and act_dart final, both with that setting, on val seeds 50000-50049
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
log() { echo "$(date '+%F %T') $*"; }
running() { case $(systemctl --user show -p ActiveState --value act-dart) in active|activating|reloading) return 0;; *) return 1;; esac; }
while running; do sleep 60; done   # 'activating' = waiting for Restart=on-failure
[ "$(readlink outputs/train/act_dart/checkpoints/last)" = "${FINAL_STEP:-200000}" ] || { log "act-dart stopped before ${FINAL_STEP:-200000} (last=$(readlink outputs/train/act_dart/checkpoints/last)); not continuing"; exit 1; }
log "act-dart finished: last -> $(readlink outputs/train/act_dart/checkpoints/last)"

V2=outputs/checkpoints/best_v2/pretrained_model
run() {  # tag, args...
  local t=$1; shift
  [ -e "outputs/eval/$t.json" ] && { log "skip $t (exists)"; return; }
  log "start $t"; python scripts/06_evaluate.py "$@" < /dev/null 2>&1 | grep -a "^id:\|Error"; log "done $t"
}
run val_best_v2_n20 --ckpt $V2 --tag n20 --n-action-steps 20
run val_best_v2_n10 --ckpt $V2 --tag n10 --n-action-steps 10
run val_best_v2_ens --ckpt $V2 --tag ens --ensemble 0.01

BEST=$(python - <<'EOF'
import json
f = {"n50": "val_400000_act_peg_n50", "n20": "val_best_v2_n20", "n10": "val_best_v2_n10", "ens": "val_best_v2_ens"}
r = []
for k, v in f.items():
    d = json.load(open(f"outputs/eval/{v}.json"))["id"]
    r.append((-d["success"], d["insert_xy_mm"]["mean"] if d["insert_xy_mm"]["mean"] is not None else 1e9, k != "n50", k))
    print(f"# {k}: {d['success']}/{d['n']} insert xy mean {d['insert_xy_mm']['mean']}", flush=True, file=__import__('sys').stderr)
print(min(r)[3])
EOF
)
log "best setting: $BEST"
case $BEST in n50) A=(--n-action-steps 50);; n20) A=(--n-action-steps 20);; n10) A=(--n-action-steps 10);; ens) A=(--ensemble 0.01);; esac

while [ "$(date +%H%M)" -lt 1500 ]; do sleep 30; done
DART=outputs/train/act_dart/checkpoints/$(readlink outputs/train/act_dart/checkpoints/last)/pretrained_model
run "val_best_v2_${BEST}_v50" --ckpt $V2 --tag "${BEST}_v50" --n 50 "${A[@]}"
run "val_$(basename "$(dirname "$DART")")_act_dart_${BEST}_v50" --ckpt "$DART" --tag "act_dart_${BEST}_v50" --n 50 "${A[@]}"
log "FINAL_SELECT_DONE"
