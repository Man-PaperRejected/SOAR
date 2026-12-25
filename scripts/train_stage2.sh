#!/usr/bin/env bash
set -euo pipefail

# One-click SOAR Stage-2 multi-round semi-supervised training.
# Usage:
#   bash scripts/train_stage2.sh <dior|dota> [stage1_ckpt] [gpus=0,1]

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/train_stage2.sh <dior|dota> [stage1_ckpt] [gpus=0,1]"
  exit 1
fi

DATASET="$(echo "$1" | tr "[:upper:]" "[:lower:]")"
GPUS="${3:-0,1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

IMG_PREFIX="${SOAR_IMG_PREFIX:-/data/Dataset/DOTA_DIOR/DD/train2017/}"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

latest_ckpt() {
  local dir="$1"
  local best
  best="$(ls -t "${dir}"/best_gzsd_HM_*.pth 2>/dev/null | head -n 1 || true)"
  if [ -n "${best}" ]; then
    echo "${best}"
    return 0
  fi
  ls -t "${dir}"/iter_*.pth "${dir}"/epoch_*.pth 2>/dev/null | head -n 1 || true
}

case "${DATASET}" in
  dior)
    S1_CFG="configs/soar_swint_dior_stage1.py"
    S2_CFG="configs/soar_swint_dior_stage2.py"
    S1_CKPT="${2:-work_dirs/soar/dior_stage1/epoch_18.pth}"
    UNLAB_ANN="work_dirs/soar/data/dior/dior_unlabeled.json"
    EMB_PRI="work_dirs/soar/data/embeddings/mgl_dior_vitl14_llm_v2_weighted.pth"
    EMB_AUX="work_dirs/soar/data/embeddings/mgl_dior_vitl14_ori.pth"
    PC_JSON="resources/dior_pseudo_schedule.json"
    OUT_ROOT="work_dirs/soar/dior_stage2"
    DATA_OUT="work_dirs/soar/data/dior"
    EXTRA_PSEUDO=(--airport-min-max-wh 160.0 --suppress-nov-by-base-iou 0.65)
    ITERS=(8000 6400 4800)
    LRS=(5e-5 3e-5 2e-5)
    MILESTONES=(6000 4800 3600)
    RATIOS=("[1,1]" "[1,1]" "[1,1]")
    MASKS=(True True True)
    UNSUP_WS=(0.8 0.8 0.8)
    ;;
  dota)
    S1_CFG="configs/soar_swint_dota_stage1.py"
    S2_CFG="configs/soar_swint_dota_stage2.py"
    S1_CKPT="${2:-work_dirs/soar/dota_stage1/epoch_12.pth}"
    UNLAB_ANN="work_dirs/soar/data/dota/dota_unlabeled.json"
    EMB_PRI="work_dirs/soar/data/embeddings/mgl_dota_vitl14_llm_v2_weighted.pth"
    EMB_AUX="work_dirs/soar/data/embeddings/mgl_dota_vitl14_ori.pth"
    PC_JSON="resources/dota_pseudo_schedule.json"
    OUT_ROOT="work_dirs/soar/dota_stage2"
    DATA_OUT="work_dirs/soar/data/dota"
    EXTRA_PSEUDO=(--airport-min-max-wh 0.0 --suppress-nov-by-base-iou 0.50)
    ITERS=(4800 4800 3200)
    LRS=(5e-5 3e-5 2e-5)
    MILESTONES=(3200 3200 2400)
    RATIOS=("[1,1]" "[1,1]" "[2,1]")
    MASKS=(True False False)
    UNSUP_WS=(1.0 1.0 0.8)
    ;;
  *)
    echo "Error: dataset must be 'dior' or 'dota', got '${DATASET}'"
    exit 1
    ;;
esac

if [ ! -f "${S1_CKPT}" ]; then
  echo "Missing Stage-1 checkpoint: ${S1_CKPT}"
  echo "Run scripts/train_stage1.sh ${DATASET} first, or pass an explicit checkpoint path."
  exit 1
fi

mkdir -p "${OUT_ROOT}" "${DATA_OUT}"
MAX_ROUNDS=3
PREV_CKPT="${S1_CKPT}"
PREV_CFG="${S1_CFG}"

for R in 1 2 3; do
  IDX=$((R - 1))
  R_DIR="${OUT_ROOT}/r${R}"
  PSEUDO_JSON="${DATA_OUT}/${DATASET}_unlabeled_vlm_pseudo_r${R}.json"
  RAW_PREFIX="${DATA_OUT}/${DATASET}_unlab_r${R}_raw"

  echo "[SOAR Stage-2] dataset=${DATASET} | round=${R}/${MAX_ROUNDS} | pseudo generation from ${PREV_CKPT}"
  PYTHON="${PY}" bash "${SCRIPT_DIR}/run_stage2_iter.sh" \
    "${PREV_CFG}" "${PREV_CKPT}" "${UNLAB_ANN}" "${IMG_PREFIX}" \
    "${EMB_PRI}" "${EMB_AUX}" "${R}" "${MAX_ROUNDS}" \
    "${PC_JSON}" "${PSEUDO_JSON}" "${RAW_PREFIX}" "${GPUS}" \
    "${EXTRA_PSEUDO[@]}"

  echo "[SOAR Stage-2] dataset=${DATASET} | round=${R}/${MAX_ROUNDS} | training (${ITERS[$IDX]} iters, lr=${LRS[$IDX]})"
  PYTHON="${PY}" bash "${SCRIPT_DIR}/run_exp.sh" "${S2_CFG}" "${GPUS}" \
    --work-dir "${R_DIR}" \
    --cfg-options \
      "load_from=${PREV_CKPT}" \
      "work_dir=${R_DIR}" \
      "train_dataloader.dataset.datasets.1.ann_file=${PSEUDO_JSON}" \
      "train_dataloader.sampler.source_ratio=${RATIOS[$IDX]}" \
      "train_cfg.max_iters=${ITERS[$IDX]}" \
      "optim_wrapper.optimizer.lr=${LRS[$IDX]}" \
      "param_scheduler.1.end=${ITERS[$IDX]}" \
      "param_scheduler.1.milestones=[${MILESTONES[$IDX]}]" \
      "model.soar_cfg.mask_unseen_in_labeled=${MASKS[$IDX]}" \
      "model.soar_cfg.unsup_weight=${UNSUP_WS[$IDX]}"

  PREV_CKPT="$(latest_ckpt "${R_DIR}")"
  PREV_CFG="${S2_CFG}"
  if [ -z "${PREV_CKPT}" ]; then
    echo "Error: no checkpoint found in ${R_DIR} after round ${R}."
    exit 1
  fi
done

echo "[SOAR Stage-2] complete. Final checkpoint: ${PREV_CKPT}"
