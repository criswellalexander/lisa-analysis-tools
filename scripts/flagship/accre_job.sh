# shellcheck shell=bash
# ACCRE job-phase helpers for the flagship launchers (accre-global-fit fork).
#
# SOURCED, not executed, from the job phase of every generated
# submit_gf_<run>.sh and from accre_mpi_smoke.sh, so the MPI launch line lives
# in exactly one place. Expects the erebor-env-2 conda env to be active (its
# Open MPI 5 `mpiexec` must be first on PATH) and the cwd to be the LAT clone.
#
#   gf_mpiexec CMD...        launch CMD on ${SLURM_NTASKS} ranks (one node), or
#                            on ${GF_NTASKS} ranks in place (GF_RUN_HERE=1)
#   gf_write_run_record DIR  write env / git / pip / launcher copy to
#                            DIR/run_records/<jobid>_<UTC stamp>/

# Launch CMD under the env's Open MPI on a single node.
#
# Transport: pml ob1 + btl self,sm = Open MPI's own point-to-point layer over
# shared memory. The ranks exchange only pickled HOST data (no CuPy buffers go
# through MPI), so UCX -- and its CUDA memory hooks and plugin path -- is kept
# out of the job entirely.
# Binding: each rank gets SLURM_CPUS_PER_TASK dedicated cores (slot:PE=N);
# its EMRI trajectory-pool workers inherit that mask, so they do not all
# share one core (sources/emri/direct_signal_gen.py warns when they do).
# Rank count / cores per rank: GF_NTASKS / GF_CPUS_PER_RANK when the launcher's
# in-place mode set them, else the Slurm allocation's.
# Returns 2 without launching on a multi-node allocation (not ported); in place
# (GF_RUN_HERE=1) the run uses this node only, so that check is skipped.
gf_mpiexec() {
  if [ "${GF_RUN_HERE:-0}" != "1" ] && [ "${SLURM_NNODES:-1}" -gt 1 ]; then
    echo "[MPI] REFUSING: SLURM_NNODES=${SLURM_NNODES} > 1. Multi-node launch is not"
    echo "[MPI]   ported to Open MPI on ACCRE (accre_job.sh); use a 1-node shape."
    return 2
  fi
  # The cluster's sticky modules export Open MPI / PRRTE / Intel MPI / UCX
  # settings meant for THEIR builds (e.g. OMPI_MCA_btl=^openib,ofi, and
  # UCX_MODULE_DIR -> ucx-cuda 1.14 plugins via cuda/12.9). Drop them so the
  # conda Open MPI runs only on the flags below.
  local _v _dropped=()
  for _v in $(compgen -e); do
    case "${_v}" in
      OMPI_MCA_*|PRTE_MCA_*|PMIX_MCA_*|I_MPI_*|UCX_MODULE_DIR)
        _dropped+=("${_v}"); unset "${_v}" ;;
    esac
  done
  echo "[MPI] cleared inherited: ${_dropped[*]:-(none)}"
  local _cmd=(mpiexec -n "${GF_NTASKS:-${SLURM_NTASKS:-3}}"
              --mca pml ob1 --mca btl self,sm
              --map-by "slot:PE=${GF_CPUS_PER_RANK:-${SLURM_CPUS_PER_TASK:-1}}" --bind-to core
              --report-bindings "$@")
  echo "[MPI] $(command -v mpiexec) ($(mpiexec --version 2>/dev/null | head -1))"
  echo "[MPI] ${_cmd[*]}"
  if [ "${GF_RUN_HERE:-0}" = "1" ]; then
    # In place: hide any enclosing Slurm allocation from mpiexec, so Open MPI
    # sizes its slots from this node's CPU set, not from the allocation's task
    # count (an interactive job typically grants 1 task).
    ##NEEDS REVIEW: that dropping SLURM_* fully disables Open MPI's Slurm support
    ## has been seen to work (local 4-rank smoke run), not checked in Open MPI docs.
    ( for _v in $(compgen -e); do
        case "${_v}" in SLURM_*) unset "${_v}" ;; esac
      done
      exec "${_cmd[@]}" )
  else
    "${_cmd[@]}"
  fi
}

# Write a record of what this job ran into DIR/run_records/<jobid>_<stamp>/.
#
# ACCRE's Slurm keeps neither job scripts nor environments
# (AccountingStoreFlags=job_comment), so the run keeps its own:
#   env.txt         `env | sort`, values of secret-looking names masked
#   git.txt         branch, HEAD, status and full diff of every stack repo
#                   (captures the BBHx/GBGPU local patches)
#   pip_freeze.txt  `python -m pip freeze`
#   job.txt         `scontrol show job` (command, workdir, TRES)
#   launcher.sh     copy of $0 (inside a job: slurmd's copy of the script run)
# Never fails the job: every problem is a [RUNREC] warning.
gf_write_run_record() {
  local _dir="${1:?gf_write_run_record DIR}/run_records/${SLURM_JOB_ID:-manual}_$(date -u +%Y%m%dT%H%M%SZ)"
  if ! mkdir -p "${_dir}"; then
    echo "[RUNREC] WARNING: cannot create ${_dir}; no run record."; return 0
  fi
  env | sort | sed -E 's/^([A-Za-z_][A-Za-z0-9_]*(TOKEN|SECRET|PASSWORD|PASSWD|KEY|CREDENTIAL)[A-Za-z0-9_]*)=.*/\1=<masked>/I' \
    > "${_dir}/env.txt" || echo "[RUNREC] WARNING: env.txt failed"
  python -m pip freeze > "${_dir}/pip_freeze.txt" 2>/dev/null \
    || echo "[RUNREC] WARNING: pip freeze failed"
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    scontrol show job "${SLURM_JOB_ID}" > "${_dir}/job.txt" 2>/dev/null \
      || echo "[RUNREC] WARNING: scontrol show job failed"
  fi
  cp -f "$0" "${_dir}/launcher.sh" 2>/dev/null || echo "[RUNREC] WARNING: copy of $0 failed"
  # Repo of each stack package, found from its import location WITHOUT
  # importing it (find_spec), de-duplicated by git top-level.
  local _repo _seen=" "
  {
    for _repo in $(python - <<'PYEOF' 2>/dev/null
import importlib.util, os
for m in ("lisatools", "gbgpu", "bbhx", "few", "eryn", "gpubackendtools",
          "fastlisaresponse", "phentax"):
    try:
        s = importlib.util.find_spec(m)
    except Exception:
        s = None
    if s is not None and s.origin:
        print(os.path.dirname(s.origin))
PYEOF
    ); do
      _repo=$(git -C "${_repo}" rev-parse --show-toplevel 2>/dev/null) || continue
      case "${_seen}" in *" ${_repo} "*) continue ;; esac
      _seen="${_seen}${_repo} "
      echo "===== ${_repo}"
      echo "branch: $(git -C "${_repo}" rev-parse --abbrev-ref HEAD 2>/dev/null)"
      echo "HEAD:   $(git -C "${_repo}" rev-parse HEAD 2>/dev/null)"
      echo "--- status --short"
      git -C "${_repo}" status --short 2>/dev/null
      echo "--- diff HEAD"
      git -C "${_repo}" diff HEAD 2>/dev/null
      echo
    done
  } > "${_dir}/git.txt" || echo "[RUNREC] WARNING: git.txt failed"
  echo "[RUNREC] run record -> ${_dir}"
  return 0
}
