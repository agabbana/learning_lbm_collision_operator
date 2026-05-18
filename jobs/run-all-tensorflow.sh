#!/usr/bin/env bash
#SBATCH --job-name=lbm-tf
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/%x-%j.out
#SBATCH --error=jobs/logs/%x-%j.err
#
# Submit with:  sbatch jobs/run-all-tensorflow.sh
# (Run this from the project root, NOT from inside jobs/.)
#
# Inspecting TensorBoard during or after the run (run on the login node):
#   uv run tensorboard --logdir artifacts-run-all-tensorflow/tensorboard_logs --port 6006
# Then on your machine:
#   ssh -NL 6006:localhost:6006 <user>@snellius.surf.nl
#
# Switching to GPU (requires `uv add tensorflow[and-cuda]` first):
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18      # gpu_a100 allows ~18 CPUs / GPU
#
# Logs go to jobs/logs/<jobname>-<jobid>.{out,err}; the directory is created
# below if it does not yet exist.

set -euo pipefail

############################################
# 0. timing — capture the wall clock at job start
############################################
JOB_START_EPOCH=$(date +%s)
JOB_START_HUMAN=$(date -Is)
echo "[job] Started at ${JOB_START_HUMAN}"
echo "[job] SLURM_JOB_ID=${SLURM_JOB_ID:-<not-in-slurm>} on $(hostname -s)"

############################################
# 1. project root + log dir
############################################
# Slurm copies the batch script into a spool directory and runs it from
# there, so $BASH_SOURCE[0] cannot locate the project. Use $SLURM_SUBMIT_DIR
# (the directory `sbatch` was invoked from) and fall back to the script path
# for direct/local execution. SBATCH --output paths are also relative to
# $SLURM_SUBMIT_DIR, so always submit this from the project root.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi
cd "$PROJECT_ROOT"
mkdir -p jobs/logs

echo "[job] Project root: ${PROJECT_ROOT}"

############################################
# 2. environment — same modules as the setup script
############################################
if ! command -v module >/dev/null 2>&1; then
    if [[ -f /etc/profile.d/lmod.sh ]]; then
        # shellcheck disable=SC1091
        source /etc/profile.d/lmod.sh
    fi
fi

module purge
module load 2024
module load Python/3.12.3-GCCcore-13.3.0

export PATH="$HOME/.local/bin:$PATH"  # for uv

echo "[job] Loaded modules:"
module list 2>&1 | sed 's/^/         /'

############################################
# 3. point TF / numba at the allocated cores
############################################
NCPU="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${NCPU}"
export TF_NUM_INTRAOP_THREADS="${NCPU}"
export TF_NUM_INTEROP_THREADS=2
export NUMBA_NUM_THREADS="${NCPU}"
echo "[job] CPUs allocated: ${NCPU}"

############################################
# 4. run training + simulation
############################################
# `uv run` activates .venv automatically and uses uv.lock for reproducibility.
# -u flushes stdout so the .out file streams instead of buffering.
echo "[job] Launching run-all-tensorflow.py ..."
uv run python -u run-all-tensorflow.py

RUN_RC=$?

############################################
# 5. timing — print wall clock at job end
############################################
JOB_END_EPOCH=$(date +%s)
JOB_END_HUMAN=$(date -Is)
ELAPSED_SECONDS=$(( JOB_END_EPOCH - JOB_START_EPOCH ))
ELAPSED_HMS=$(printf '%02d:%02d:%02d' \
    $(( ELAPSED_SECONDS / 3600 )) \
    $(( (ELAPSED_SECONDS % 3600) / 60 )) \
    $(( ELAPSED_SECONDS % 60 )))

echo "[job] Finished at ${JOB_END_HUMAN}"
echo "[job] Exit code: ${RUN_RC}"
echo "[job] Total wall time: ${ELAPSED_SECONDS}s (${ELAPSED_HMS})"

# Slurm also records this; print it after the job lands so it's in the same
# log next to our own timing.
if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v sacct >/dev/null 2>&1; then
    echo "[job] sacct view (Elapsed / MaxRSS / State):"
    sacct -j "${SLURM_JOB_ID}" \
        --format=JobID,JobName,Partition,Elapsed,MaxRSS,State \
        2>&1 | sed 's/^/         /'
fi

exit "${RUN_RC}"
