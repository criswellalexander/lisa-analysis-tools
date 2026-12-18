#!/bin/bash -l
# Watcher job for the unattended flagship chain (scripts/flagship/chain.py).
# Submitted by `chain.py start` and by each watcher for its successor; not
# meant to be submitted by hand. It gets only HOME/USER and the GF_CHAIN_*
# knobs (sbatch --export=<list>); the login shell (-l) builds the rest, which
# also defines Lmod's exported `module` function the launchers need.
#SBATCH --job-name=gf_chain_watch
#SBATCH --partition=batch          # CPU partition: the watcher only polls Slurm and reads h5 attrs
#SBATCH --account=taylor_group     # the CPU account (taylor_group_acc is batch_gpu only)
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=200:00:00           # hands over to its queued successor ~30 min before this
#SBATCH --mail-type=FAIL           # a halted chain exits 1 -> FAIL mail
set -uo pipefail
GF_CONDA_ROOT=/data/taylor_group/alexander_criswell/misc_software/miniconda3
set +u
source "${GF_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${GF_CONDA_ENV:-erebor-env-2}"   # python + h5py only; no CUDA needed here
set -u
echo "[chain-watch] job ${SLURM_JOB_ID} on $(hostname -s) at $(date -u +%FT%TZ); python $(command -v python)"
exec python "${GF_CHAIN_PY}" watch
