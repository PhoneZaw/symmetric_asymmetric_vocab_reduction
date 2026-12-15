#!/usr/bin/env bash
# Fine-tune the four main English-Myanmar models with two seeds.
#
# The published checkpoints used seed 42. This script uses two other seeds.
# Change SEEDS below if you want different ones. Nothing under models/ is
# written. Each seed gets its own directory:
#
#   results/seed-finetune/seed-1/en-my/
#   results/seed-finetune/seed-2/en-my/
#
# Four models, three fine-tunes per seed. The full-model fine-tune is the
# baseline model, and ft_then_prune prunes that same run:
#
#   1. ft_then_prune    mbart-large-50-m2m-my-ft
#                       symmetric-mbart-ft-en-my
#   2. prune_then_ft    symmetric-mbart-en-my
#                       symmetric-mbart-en-my-ft
#   3. asymmetric       asymmetric-mbart-en-my
#                       asymmetric-mbart-en-my-ft/final-model
#
# One fine-tune is about 1.5-3 hours, so six fine-tunes is about 9-15 hours.
# A finished step is skipped when you start the script again. A step that
# stopped halfway is deleted and trained again, because the builders refuse
# to write into a directory that already exists.
#
# Start it so it keeps going after the terminal closes:
#
#   mkdir -p results/seed-finetune
#   setsid nohup bash scripts/finetune_seeds.sh \
#       > results/seed-finetune/run.out 2>&1 < /dev/null &
#
# Follow it with:  tail -f results/seed-finetune/run.out
# Stop it with:    pkill -f scripts/finetune_seeds.sh; pkill -f "scripts/build.py"

set -uo pipefail

# CODE is the project folder (the parent of scripts/). PY is the Python to
# use; it defaults to .venv/bin/python in the project folder when that
# exists. Override any of CODE, PY, or OUT from the environment.
CODE=${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
if [ -z "${PY:-}" ]; then
    if [ -x "$CODE/.venv/bin/python" ]; then PY=$CODE/.venv/bin/python; else PY=python; fi
fi
OUT=${OUT:-$CODE/results/seed-finetune}
SEEDS=(1 2)

export PYTHONPATH=$CODE
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

mkdir -p "$OUT/logs"
STATUS=$OUT/status.tsv
touch "$STATUS"
cd "$CODE" || exit 1

stamp() { date '+%F %T'; }

if [ "${ALLOW_BUSY_GPU:-0}" != 1 ] && nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "[$(stamp)] The GPU is already in use. Wait, or set ALLOW_BUSY_GPU=1."
    nvidia-smi --query-compute-apps=pid,process_name --format=csv
    exit 1
fi

step() {
    local name=$1
    shift
    if grep -q "^${name}	0	" "$STATUS"; then
        echo "[$(stamp)] SKIP  $name (passed earlier)"
        return 0
    fi
    echo "[$(stamp)] START $name"
    local start=$SECONDS
    "$@" > "$OUT/logs/$name.log" 2>&1
    local rc=$?
    local minutes=$(( (SECONDS - start) / 60 ))
    printf '%s\t%s\t%s min\t%s\n' "$name" "$rc" "$minutes" "$(stamp)" >> "$STATUS"
    if [ "$rc" -eq 0 ]; then
        echo "[$(stamp)] DONE  $name (${minutes} min)"
    else
        echo "[$(stamp)] FAIL  $name rc=$rc (${minutes} min), see $OUT/logs/$name.log"
    fi
    return 0
}

clear_unless_done() {
    local name=$1
    shift
    if grep -q "^${name}	0	" "$STATUS"; then
        return 0
    fi
    local path
    for path in "$@"; do
        if [ -e "$path" ]; then
            echo "[$(stamp)] Removing unfinished $path"
            rm -rf "$path"
        fi
    done
}

echo "[$(stamp)] Seeds: ${SEEDS[*]}"
echo "[$(stamp)] Output: $OUT"

for seed in "${SEEDS[@]}"; do
    root=$OUT/seed-$seed/en-my
    mkdir -p "$root"

    clear_unless_done "seed${seed}_ft_then_prune" \
        "$root/mbart-large-50-m2m-my-ft" \
        "$root/symmetric-mbart-ft-en-my"
    step "seed${seed}_ft_then_prune" \
        "$PY" scripts/build.py symmetric --lang my --order ft_then_prune \
        --threshold 1e-6 --seed "$seed" --root "$root"

    clear_unless_done "seed${seed}_prune_then_ft" \
        "$root/symmetric-mbart-en-my" \
        "$root/symmetric-mbart-en-my-ft"
    step "seed${seed}_prune_then_ft" \
        "$PY" scripts/build.py symmetric --lang my --order prune_then_ft \
        --threshold 1e-6 --seed "$seed" --root "$root"

    clear_unless_done "seed${seed}_asymmetric" \
        "$root/asymmetric-mbart-en-my" \
        "$root/asymmetric-mbart-en-my-ft"
    step "seed${seed}_asymmetric" \
        "$PY" scripts/build.py asymmetric --lang my \
        --threshold 1e-6 --seed "$seed" --root "$root"
done

echo
echo "[$(stamp)] Finished. Step results:"
column -t -s $'\t' "$STATUS"
