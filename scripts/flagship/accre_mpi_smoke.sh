#!/bin/bash
# ACCRE MPI smoke test for the flagship launchers (accre-global-fit fork).
#
# Runs the launchers' EXACT MPI launch (gf_mpiexec in accre_job.sh) on a short
# job WITHOUT the Mojito data, and checks rank count, core binding, the real
# driver's rank layout / per-rank GPU selection, and the run record:
#
#   sbatch scripts/flagship/accre_mpi_smoke.sh             # 2 H200 / 4 ranks
#   sbatch --gres=gpu:nvidia_h200:4 --ntasks=6 \
#          --export=ALL,NGPUS=4 scripts/flagship/accre_mpi_smoke.sh
#
# Rank count = NGPUS compute ranks (head included) + saver + monitor.
# Overrides: RUN (whose launcher exports to load, default 3mo), SMOKE_DIR,
# GF_CONDA_ENV, LAT_ROOT. Exit 0 only if every probe passes.
#SBATCH --job-name=gf_mpi_smoke
#SBATCH --partition=batch_gpu
#SBATCH --account=taylor_group_acc
#SBATCH --gres=gpu:nvidia_h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=/data/taylor_group/alexander_criswell/LISA/global_fit_tests/accre_mpi_smoke_%j.log

set -euo pipefail

# ---- environment: same block as scripts/flagship/launcher.sh.in --------------
set +u
if [ -n "${VIRTUAL_ENV:-}" ]; then   # leave a caller's venv (see launcher.sh.in)
  PATH=$(printf '%s' "${PATH}" | tr ':' '\n' | grep -v -x -F "${VIRTUAL_ENV}/bin" | paste -sd: -)
  unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT PYTHONHOME
fi
source /data/taylor_group/alexander_criswell/misc_software/miniconda3/etc/profile.d/conda.sh
while [ "${CONDA_SHLVL:-0}" -gt 0 ]; do conda deactivate || break; done
module purge >/dev/null 2>&1 || true
module load cuda/12.9
conda activate "${GF_CONDA_ENV:-erebor-env-2}"
set -u
cd "${LAT_ROOT:-/data/taylor_group/alexander_criswell/LISA/software/global-fit/LISAanalysistools}"
echo "[ENV] conda env ${CONDA_DEFAULT_ENV:-?} | python $(command -v python) | LAT ${PWD}"
source scripts/flagship/accre_job.sh

# ---- the launcher's knobs, as the job would see them -------------------------
# Every `export NAME=...` line of the generated launcher (as RecipeCompositionTest
# does), then the in-job layout values the launcher derives from the allocation.
RUN=${RUN:-3mo}
STORE_DIR=${SMOKE_DIR:-/data/taylor_group/alexander_criswell/LISA/global_fit_tests/accre_mpi_smoke/${SLURM_JOB_ID:-manual}}
mkdir -p "${STORE_DIR}"
set +u; set -a
eval "$(grep -E '^export [A-Z0-9_]+=' "scripts/flagship/submit_gf_${RUN}.sh")"
set +a; set -u
export STORE_DIR FILE_STORE_DIR="${STORE_DIR}"
export NGPUS=${NGPUS:-${SLURM_GPUS_ON_NODE:-2}}
GPUS=$(printf ",%d" $(seq 0 $(( ${SLURM_GPUS_ON_NODE:-${NGPUS}} - 1 )))); export GPUS=${GPUS:1}
export GPUS_PER_RANK=${GPUS_PER_RANK:-} RANKS_PER_GPU=${RANKS_PER_GPU:-1}
export GF_MONITOR_RANK=1 GF_LEGACY_RANK_LAYOUT=0
echo "[SMOKE] RUN=${RUN} NGPUS=${NGPUS} GPUS=${GPUS} SLURM_NTASKS=${SLURM_NTASKS:-?}" \
     "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-?} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" \
     "STORE_DIR=${STORE_DIR}"

FAIL=0

# ---- probe A: ranks, node-local ranks, binding, allreduce --------------------
# Rank 0 checks: world size == SLURM_NTASKS, every rank holds exactly
# SLURM_CPUS_PER_TASK cores and no two ranks share a core, allreduce sums.
PROBE_A='
import os, sys
from mpi4py import MPI
w = MPI.COMM_WORLD
r, n = w.Get_rank(), w.Get_size()
local = w.Split_type(MPI.COMM_TYPE_SHARED, key=r).Get_rank()
aff = sorted(os.sched_getaffinity(0))
rows = w.gather((r, local, aff, os.environ.get("CUDA_VISIBLE_DEVICES", "")), root=0)
total = w.allreduce(r, op=MPI.SUM)
rc = 0
if r == 0:
    print("[PROBE-A]", MPI.Get_library_version().splitlines()[0], flush=True)
    want_n = int(os.environ.get("SLURM_NTASKS", n))
    want_c = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    seen = set()
    for rank, loc, cores, cvd in rows:
        print(f"[PROBE-A] rank {rank} local {loc} cores {len(cores)} "
              f"[{cores[0]}..{cores[-1]}] CUDA_VISIBLE_DEVICES={cvd}", flush=True)
        if len(cores) != want_c or seen & set(cores):
            print(f"[PROBE-A] FAIL: rank {rank} binding (want {want_c} unshared cores)")
            rc = 1
        seen |= set(cores)
    if n != want_n:
        print(f"[PROBE-A] FAIL: world size {n} != SLURM_NTASKS {want_n}"); rc = 1
    if total != n * (n - 1) // 2:
        print(f"[PROBE-A] FAIL: allreduce {total} != {n * (n - 1) // 2}"); rc = 1
    print("[PROBE-A]", "PASS" if rc == 0 else "FAIL", flush=True)
sys.exit(w.bcast(rc, root=0))
'
echo "[SMOKE] ---- probe A: MPI ranks / binding / allreduce"
gf_mpiexec python -c "${PROBE_A}" || { echo "[SMOKE] probe A FAILED"; FAIL=1; }

# ---- probe B: the real driver's rank layout + per-rank GPU selection ---------
# GF_LAYOUT_DRY_RUN=1 stops the driver right after prepare_rank (before
# fit.build() touches any data), so this runs the production MPI startup path:
# monitor split, build_fit, build_layout, select_rank_device.
echo "[SMOKE] ---- probe B: driver layout dry run"
GF_LAYOUT_DRY_RUN=1 gf_mpiexec python scripts/fstat_proposal/run_combined_staged.py \
  || { echo "[SMOKE] probe B FAILED"; FAIL=1; }

# ---- probe C: the run record ------------------------------------------------
echo "[SMOKE] ---- probe C: run record"
gf_write_run_record "${STORE_DIR}"
_rec=$(ls -d "${STORE_DIR}"/run_records/*/ 2>/dev/null | tail -1)
for f in env.txt git.txt pip_freeze.txt job.txt launcher.sh; do
  if [ -s "${_rec}${f}" ]; then echo "[PROBE-C] ${f}: $(wc -l < "${_rec}${f}") lines"
  else echo "[PROBE-C] FAIL: ${_rec}${f} missing/empty"; FAIL=1; fi
done

echo "[SMOKE] $([ "${FAIL}" = 0 ] && echo 'ALL PROBES PASSED' || echo 'SOME PROBES FAILED')"
exit "${FAIL}"
