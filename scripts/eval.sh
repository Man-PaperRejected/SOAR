#!/usr/bin/env bash
set -euo pipefail

# One-click SOAR evaluation (GZSD + ZSD-A + ZSD-B, HBB IoU=0.5).
# Usage:
#   bash scripts/eval.sh <dior|dota> <checkpoint> [gpu=0] [out_json]

if [ $# -lt 2 ]; then
  echo "Usage: bash scripts/eval.sh <dior|dota> <checkpoint> [gpu=0] [out_json]"
  exit 1
fi

DATASET="$(echo "$1" | tr "[:upper:]" "[:lower:]")"
CKPT="$2"
GPU="${3:-0}"
OUT_JSON="${4:-work_dirs/soar/eval_${DATASET}.json}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"

if [ ! -f "${CKPT}" ]; then
  echo "Error: checkpoint not found: ${CKPT}"
  exit 1
fi

case "${DATASET}" in
  dior)
    CFG="configs/soar_swint_dior_stage2.py"
    UNSEEN_ANN="work_dirs/soar/data/dior/dior_val_zsd_unseen.json"
    EXTRA_FLAGS=(
      --suppress-novel-by-base-iou 0.65
      --novel-nms-iou 0.50
      --clean-novel-subboxes
    )
    ;;
  dota)
    CFG="configs/soar_swint_dota_stage2.py"
    UNSEEN_ANN="work_dirs/soar/data/dota/dota_val_zsd_unseen.json"
    EXTRA_FLAGS=(
      --vlm-rescore
      --remoteclip-ckpt work_dirs/soar/pretrained/RemoteCLIP-ViT-L-14.pt
      --vlm-emb work_dirs/soar/data/embeddings/mgl_dota_vitl14_llm_v2_weighted.pth
      --vlm-aux-emb work_dirs/soar/data/embeddings/mgl_dota_vitl14_ori.pth
      --vlm-bg-prompts resources/aerial_bg_prompts.json
      --vlm-alpha 0.45
      --vlm-min-score 0.05
      --vlm-pad-ratios 0.05 0.15
      --flip-tta
      --novel-nms-iou 0.50
      --clean-novel-subboxes
    )
    ;;
  *)
    echo "Error: dataset must be 'dior' or 'dota', got '${DATASET}'"
    exit 1
    ;;
esac

mkdir -p "$(dirname "${OUT_JSON}")"
echo "[SOAR Eval] dataset=${DATASET} | cfg=${CFG} | ckpt=${CKPT} | gpu=${GPU} | out=${OUT_JSON}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" tools/eval_soar.py \
  "${CFG}" "${CKPT}" \
  --zsd-unseen-ann "${UNSEEN_ANN}" \
  --out "${OUT_JSON}" \
  "${EXTRA_FLAGS[@]}"
