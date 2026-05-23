#!/usr/bin/env bash
# bash scripts/report_fid.sh /data2/szhan311/lmaps/exps/inference/ffhq256-sr/LMAPS/n_0.05 --device cuda
set -euo pipefail

EXP_DIR=${1:?Usage: bash scripts/report_fid.sh <exp_dir> [extra args]}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

shift
python "${ROOT_DIR}/scripts/report_fid.py" "${EXP_DIR}" "$@"
