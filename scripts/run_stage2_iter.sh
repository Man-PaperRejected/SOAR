#!/usr/bin/env bash
set -euo pipefail

# Unified round-dynamic Stage-2 pseudo-label runner.
# Usage:
#   bash scripts/run_stage2_iter.sh \
#     <cfg> <ckpt> <unlabeled_ann> <img_prefix> <emb_primary> <emb_aux> \
#     <round_idx> <max_rounds> <per_class_json_or_path> <out_json> <raw_prefix> [gpus=0,1] [extra_args...]

CFG="$1"
CKPT="$2"
UNLAB_ANN="$3"
IMG_PREFIX="$4"
EMB_PRI="$5"
EMB_AUX="$6"
ROUND="$7"
MAX_ROUNDS="$8"
PC_JSON="$9"
OUT_JSON="${10}"
RAW_PREFIX="${11}"
GPUS="${12:-0,1}"
if [ $# -gt 12 ]; then
  shift 12
else
  shift $#
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"

if [ -f "$PC_JSON" ]; then
  PC_ARG="$(cat "$PC_JSON")"
else
  PC_ARG="$PC_JSON"
fi

IFS=, read -r -a GPU_ARR <<< "$GPUS"
NUM_SHARDS="${#GPU_ARR[@]}"

EXTRA_FLAGS=(--pad-ratios 0.05 0.15 --min-box-px 8.0 --max-proposals-per-img 100 --base-score-thr 0.30 --novel-det-thr 0.08 --novel-det-vlm-thr 0.05)
if [ "$ROUND" -ge 2 ]; then
  EXTRA_FLAGS+=(--novel-only-pass --flip-tta --no-rescue --clean-subboxes)
fi
if [ $# -gt 0 ]; then
  EXTRA_FLAGS+=("$@")
fi

SHARD_RAWS=()
PIDS=()
for i in "${!GPU_ARR[@]}"; do
  G="${GPU_ARR[$i]}"
  SRAW="${RAW_PREFIX}_s${i}.pt"
  SJSON="${RAW_PREFIX}_s${i}.json"
  SHARD_RAWS+=("$SRAW")
  CUDA_VISIBLE_DEVICES="$G" "$PY" tools/generate_r2_pseudo.py \
    --config "$CFG" --checkpoint "$CKPT" \
    --unlabeled-ann "$UNLAB_ANN" --img-prefix "$IMG_PREFIX" \
    --embedding-path "$EMB_PRI" --aux-embedding-path "$EMB_AUX" --aux-weight 0.5 \
    --bg-prompts resources/aerial_bg_prompts.json \
    --remoteclip-ckpt work_dirs/soar/pretrained/RemoteCLIP-ViT-L-14.pt \
    --round "$ROUND" --max-rounds "$MAX_ROUNDS" --per-class-thr "$PC_ARG" \
    --device cuda:0 --shard-idx "$i" --num-shards "$NUM_SHARDS" \
    --raw-cache "$SRAW" --out-json "$SJSON" "${EXTRA_FLAGS[@]}" \
    > "${RAW_PREFIX}_s${i}.log" 2>&1 &
  PIDS+=($!)
done

for PID in "${PIDS[@]}"; do
  wait "$PID"
done

"$PY" tools/generate_r2_pseudo.py \
  --unlabeled-ann "$UNLAB_ANN" --img-prefix "$IMG_PREFIX" \
  --merge-raw "${SHARD_RAWS[@]}" --raw-cache "${RAW_PREFIX}_all.pt" \
  --round "$ROUND" --max-rounds "$MAX_ROUNDS" --per-class-thr "$PC_ARG" \
  --out-json "$OUT_JSON" "${EXTRA_FLAGS[@]}"
