#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: [SOAR_DETACH=1] bash scripts/run_exp.sh <config_path> <gpu_ids> [extra train.py args...]"
  exit 1
fi

CFG="$1"
GPU="$2"
shift 2

IFS=, read -r -a GPU_ARR <<< "${GPU}"
NPROC="${#GPU_ARR[@]}"
PORT="${MASTER_PORT:-$((29500 + ($$ % 1000)))}"
DETACH="${SOAR_DETACH:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"

EXP_WORK_DIR=""
for ARG in "$@"; do
  if [ "${ARG#work_dir=}" != "${ARG}" ]; then
    EXP_WORK_DIR="${ARG#work_dir=}"
  fi
done
if [ -z "${EXP_WORK_DIR}" ]; then
  EXP_WORK_DIR=$("${PY}" -c "from mmengine.config import Config; print(Config.fromfile().work_dir)")
fi
mkdir -p "${EXP_WORK_DIR}"
GIT_REV=$(git rev-parse --short HEAD 2>/dev/null || echo "standalone")
TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)

cat <<META > "${EXP_WORK_DIR}/meta.json"
{
  "config": "${CFG}",
  "gpu": "${GPU}",
  "nproc": ${NPROC},
  "master_port": ${PORT},
  "detached": ${DETACH},
  "git_rev": "${GIT_REV}",
  "timestamp_utc": "${TS}",
  "extra_args": "$*"
}
META

echo "[run_exp] cfg=${CFG} | gpu=${GPU} | nproc=${NPROC} | port=${PORT} | detach=${DETACH} | work_dir=${EXP_WORK_DIR}"
if [ "${NPROC}" -gt 1 ]; then
  CMD=(env "CUDA_VISIBLE_DEVICES=${GPU}" "${PY}" -m torch.distributed.run \
    --nproc_per_node="${NPROC}" --master_port="${PORT}" \
    tools/train.py "${CFG}" --launcher pytorch "$@")
else
  CMD=(env "CUDA_VISIBLE_DEVICES=${GPU}" "${PY}" tools/train.py "${CFG}" "$@")
fi

if [ "${DETACH}" = "1" ]; then
  nohup "${CMD[@]}" </dev/null >> "${EXP_WORK_DIR}/train.log" 2>&1 &
  PID=$!
  echo "${PID}" > "${EXP_WORK_DIR}/train.pid"
  echo "[run_exp] detached pid=${PID} log=${EXP_WORK_DIR}/train.log"
else
  "${CMD[@]}" >> "${EXP_WORK_DIR}/train.log" 2>&1
fi
