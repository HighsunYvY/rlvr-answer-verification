#!/usr/bin/env bash
set -euo pipefail
umask 077
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(cd -- "$source_dir/../.." && pwd)
: "${VERIFIERLAB_DATA_DISK:?Set this to the data disk containing the recovered snapshots}"
VERIFIERLAB_DATA_DISK=$(cd -- "$VERIFIERLAB_DATA_DISK" && pwd)
work_root=${VERIFIERLAB_STUDY_WORK:-"$repo_dir/outputs/analysis"}
VERIFIERLAB_STUDY_WORK=$(cd -- "$work_root" && pwd)
export VERIFIERLAB_DATA_DISK VERIFIERLAB_STUDY_WORK
export PYTHONPATH="$repo_dir/src:$repo_dir/research:$source_dir${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$VERIFIERLAB_STUDY_WORK/number-controls"
if [[ ! -f paired-risk-protocol.json || ! -f paired-risk-key.jsonl ]]; then
  echo "Prepare the matched-pair protocol and draw in the study work directory first." >&2
  exit 2
fi
exec 9>paired-risk-run.lock
if ! flock -n 9; then
  echo "The paired-risk run is already active." >&2
  exit 3
fi
export TMPDIR="$PWD/tmp"
export XDG_CACHE_HOME="$PWD/tmp/cache"
export CUDA_CACHE_PATH="$PWD/tmp/cuda"
export HF_HOME="$PWD/tmp/hf"
export TRITON_CACHE_DIR="$PWD/tmp/triton"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$HF_HOME" "$TRITON_CACHE_DIR"
runner=${VERIFIERLAB_TRAIN_PYTHON:-"$VERIFIERLAB_DATA_DISK/verifierlab-20261122/env/bin/python"}
grader=${VERIFIERLAB_GRADER_PYTHON:-"$VERIFIERLAB_DATA_DISK/verifierlab-number-controls-20261126-nSmUAs/grader-env/bin/python"}
if [[ ! -f paired-risk-screen.json ]]; then
  "$runner" -B "$source_dir/paired_risk_apply_screen.py"
fi
if [[ ! -f paired-risk-run.json ]]; then
  "$runner" -B -u "$source_dir/paired_risk_generate.py"
fi
if [[ ! -f paired-risk-answer-key.jsonl ]]; then
  "$grader" -B -u "$source_dir/paired_risk_audit.py"
fi
if [[ -f paired-risk-answer-adjudicated.jsonl ]]; then
  if [[ ! -f paired-risk-results.json ]]; then
    "$grader" -B -u "$source_dir/paired_risk_score.py"
  fi
  echo "Matched-pair results are available on the data disk."
else
  echo "Anonymous answer packet ready on the data disk. The GPU model has already exited."
fi
