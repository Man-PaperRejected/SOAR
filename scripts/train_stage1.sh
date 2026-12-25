#!/usr/bin/env bash
set -euo pipefail

# One-click SOAR Stage-1 training.
# Usage:
#   bash scripts/train_stage1.sh <dior|dota> [gpus=0,1] [extra train.py args...]

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/train_stage1.sh <dior|dota> [gpus=0,1] [extra train.py args...]"
  exit 1
fi

DATASET="$(echo "$1" | tr "[:upper:]" "[:lower:]")"
GPUS="${2:-0,1}"
if [ $# -gt 2 ]; then
  shift 2
else
  shift $#
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

case "${DATASET}" in
  dior)
    CFG="configs/soar_swint_dior_stage1.py"
    REQ_FILES=(
      "work_dirs/soar/data/dior/dior_labeled_base.json"
      "work_dirs/soar/data/embeddings/mgl_dior_vitl14_llm_v2_weighted.pth"
      "work_dirs/soar/pretrained/soar_init_from_gdino_swint.pth"
    )
    ;;
  dota)
    CFG="configs/soar_swint_dota_stage1.py"
    REQ_FILES=(
      "work_dirs/soar/data/dota/dota_labeled_base.json"
      "work_dirs/soar/data/embeddings/mgl_dota_vitl14_llm_v2_weighted.pth"
      "work_dirs/soar/pretrained/soar_s1_aerial_init.pth"
    )
    ;;
  *)
    echo "Error: dataset must be 'dior' or 'dota', got '${DATASET}'"
    exit 1
    ;;
esac

for F in "${REQ_FILES[@]}"; do
  if [ ! -f "${F}" ]; then
    echo "Missing required file: ${F}"
    echo "See README.md for data and pretrained weight preparation."
    exit 1
  fi
done

echo "[SOAR Stage-1] dataset=${DATASET} | cfg=${CFG} | gpus=${GPUS}"
bash "${SCRIPT_DIR}/run_exp.sh" "${CFG}" "${GPUS}" "$@"
