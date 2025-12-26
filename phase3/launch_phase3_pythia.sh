#!/usr/bin/env bash

# Entry point that activates the env, pins GPU 2, and logs output while running
# the Pythia-1.4b pipeline inside tmux.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ ! -d "venv" ]]; then
  echo "venv virtualenv not found in ${ROOT_DIR}" >&2
  exit 1
fi

source venv/bin/activate
GPU_ID="${GPU_ID:-2}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

LOGFILE="${ROOT_DIR}/phase3_pythia.log"
echo "Logging to ${LOGFILE}"
exec > >(tee -a "${LOGFILE}") 2>&1

bash phase3/run_phase3_pythia.sh
