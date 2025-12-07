#!/bin/bash
# Helper script to run Python with HF token
# Usage: ./run_with_token.sh <your_hf_token> <python_script> [args...]

export HF_TOKEN=$1
shift

PYTHONPATH=/scratch2/f006j44:$PYTHONPATH ./venv/bin/python "$@"
