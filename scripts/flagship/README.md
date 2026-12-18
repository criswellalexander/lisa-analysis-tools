# The flagship launchers

## ACCRE (branch `accre-global-fit`)

This fork runs the launchers on ACCRE. What differs from upstream (the rest of
this README describes upstream's design, which is otherwise unchanged):

* **One node.** Every `NGPUS` (2, 4 or 8) runs on a single `batch_gpu` node:
  `--gres=gpu:nvidia_h200:<NGPUS>`, account `taylor_group_acc`,
  `--mem=<NGPUS*256>G`. The H200 GPU type is pinned because the stack is built
  `-march=native` on hgx03 (Zen 5, sm_90).
* **Environment.** The job does `module load cuda/12.9`, activates the conda env
  `erebor-env-2`, and runs from the fixed clone
  `/data/taylor_group/alexander_criswell/LISA/software/global-fit/LISAanalysistools`.
  `GPU_BACKEND=cuda12x`.
* **Paths.** `OUTPUT_ROOT` (in `runs.py`) is
  `/data/taylor_group/alexander_criswell/LISA/global_fit_tests`.
  `MOJITO_DATA_PATH` and `MOJITO_INFO_PATH` default to
  `/data/taylor_group/lisa_common_datasets/mojito_light_v1_0_1`.
* **Data cadence (`DATA_SAMPLE_RATE`).** This selects which Mojito files are
  read (`lisatools.globalfit.preprocessing.l1_folder`):
  - `0p4Hz` (the default) is the 2.5 s product, from `data/<TYPE>/L1_0p4Hz/`
    for every type.
  - `4Hz` is the 0.25 s product, from:
    - `data/<TYPE>/L1/` for most types;
    - `data/COMBINED/` for COMBINED;
    - `data/INSTRUMENT/L1/extprec/` for the noise file.

  `4Hz` only switches the files. Nothing is downsampled, and the run's
  settings (WDM grid, EMRI lookup table `DT2p5`) are tuned for 2.5 s, so `4Hz`
  is untested end to end and the launcher warns about it. Any other value is
  refused. There's no fallback to upstream's plain `L1/` layout.
* **Chain.** It's all-flagship: 3mo -> 6mo -> 9mo -> 12mo -> 18mo -> 24mo, each a
  `gf_prod_<run>_flagship` store. The 9mo no longer mirrors upstream's live v9
  run, so `NineMonthIdentityTest` is skipped.
* **MPI.** The job runs the driver through `gf_mpiexec` in
  `scripts/flagship/accre_job.sh`, which uses the env's conda-forge Open MPI 5:
  ```
  mpiexec -n $SLURM_NTASKS --mca pml ob1 --mca btl self,sm \
          --map-by slot:PE=$SLURM_CPUS_PER_TASK --bind-to core --report-bindings
  ```
  - Messages go over shared memory, with no UCX; the ranks exchange only pickled
    host data.
  - Each rank gets its `--cpus-per-task` cores to itself, which its EMRI
    trajectory workers inherit.
  - The cluster modules' `OMPI_MCA_*`, `PRTE_MCA_*`, `I_MPI_*` and
    `UCX_MODULE_DIR` settings are cleared first.
  - Multi-node is not ported: `NODES>1` is refused at submit, and
    `SLURM_NNODES>1` is refused in the job.
* **Run record.** Before the launch, `gf_write_run_record` writes
  `${STORE_DIR}/run_records/<jobid>_<UTC>/`, because ACCRE's Slurm keeps no job
  scripts or environments. It contains:
  - `env.txt`, with secret-looking names masked;
  - `git.txt`, with branch, HEAD, status and diff of every stack repo;
  - `pip_freeze.txt`;
  - `job.txt`, from `scontrol show job`;
  - `launcher.sh`, the script as run.
* **MPI smoke test.** `sbatch scripts/flagship/accre_mpi_smoke.sh` checks the
  same launch without the Mojito data, on 2 H200s with 4 ranks in about 20
  minutes:
  - rank count, per-rank core binding and an allreduce;
  - the real driver's rank layout and GPU picks (`GF_LAYOUT_DRY_RUN=1`);
  - the run record.

  It ends with `ALL PROBES PASSED` / exit 0. For other shapes, set `--gres`,
  `--ntasks` and `NGPUS` on the `sbatch` line (see the script header).

* **Interactive / in-place runs.** `./scripts/flagship/submit_gf_<run>.sh --here`
  (or `GF_RUN_HERE=1`) runs the job in the current shell instead of submitting
  it. Use it, for example, inside an interactive allocation or on any GPU
  node.
  - **GPUs:** it uses the GPUs it can see: `CUDA_VISIBLE_DEVICES` if set,
    otherwise `nvidia-smi`. It rounds down to 8, 4 or 2 (the batch shapes) and
    uses the first ones. `NGPUS=2|4|8` picks fewer; fewer than 2 GPUs is
    refused.
  - **Cores:** each rank gets the batch request (`2 + EMRI_TRAJ_WORKERS`),
    capped by the shell's CPU set. It warns when it has to give less.
  - **RAM and time:** the cgroup memory limit and the node's free RAM are
    reported only, with no threshold. Inside a Slurm job it also reports the
    allocation's remaining time, since the run dies when the allocation ends.
  - **Output:** the store is the run's default; set `STORE_DIR=/path` to put it
    elsewhere. All output is also written to
    `${STORE_DIR}/interactive_<host>_<UTC>.log`. The run is in the foreground,
    so start it inside tmux or screen (it warns otherwise).
  - **Preview:** `--here --plan` prints the detected resources and the rank plan,
    then exits without launching.

* **Unattended chain** (`chain.py`, `chain_watch.sbatch`). Runs the remaining
  chain without you:
  ```
  python scripts/flagship/chain.py start --ngpus 2 --mail-user ADDR   # 6mo -> 24mo
  python scripts/flagship/chain.py status
  python scripts/flagship/chain.py stop     # watchers only; run jobs keep running
  ```
  - **Options:** `--from` and `--to` pick a sub-chain (default `6mo`..`24mo`).
    `--env K=V` (repeatable) adds a launch-line knob to every run, e.g.
    `WALLTIME`.
  - **Runs:** each run is a normal sbatch of its launcher, with the `NGPUS` given
    at start. The next run is submitted once its parent's store reaches
    `NUM_ITERATIONS`, read from the h5 attr `global_fit.iteration`.
  - **When a job ends early:**
    - TIMEOUT: resubmitted, which resumes the store. There's no limit.
    - CANCELLED: halts the chain.
    - Any other end, including a store short of `NUM_ITERATIONS`: resubmitted up
      to 3 times per run, then the chain halts.
  - **The watcher:** a 1-core job on `batch` (account `taylor_group`, 200 h). It
    queues its successor (`afterany`) as soon as it starts, and leaves about
    30 min before its limit. A crashed or killed watcher is therefore replaced
    as well.
  - **Mail:** run jobs mail on END and FAIL. A halt makes the watcher exit 1, so
    it mails FAIL.
  - **State:** `${OUTPUT_ROOT}/flagship_chain/` holds `state.json`, `chain.log`
    (one line per event), `watch_<job>.log` and `submit_<run>_<UTC>.log` (each
    launcher's output). After a halt, fix the cause and
    `start --from <run>`; the old state is kept as `state_<UTC>.json`.

Overrides on the launch line (none needs a rebuild):

| Knob | Default |
|---|---|
| `NGPUS` | 4 |
| `PARTITION` | `batch_gpu` |
| `ACCOUNT` | `taylor_group_acc` |
| `GPU_TYPE` | `nvidia_h200` |
| `MEM` | `<NGPUS*256>G` |
| `WALLTIME` | `200:00:00` (any Slurm time format; `batch_gpu` max 14 days) |
| `NODES` | 1 |
| `GF_CONDA_ENV` | `erebor-env-2` |
| `LAT_ROOT` | the fixed clone above |
| `GPU_BACKEND` | `cuda12x` |
| `MOJITO_DATA_PATH` / `MOJITO_INFO_PATH` | the Mojito path above |
| `DATA_SAMPLE_RATE` | `0p4Hz` (or `4Hz`; see Data cadence) |

```
NGPUS=2 ./scripts/flagship/submit_gf_3mo.sh   # 1 node x 2 H200, 4 ranks
./scripts/flagship/submit_gf_3mo.sh           # NGPUS=4: 1 node x 4 H200, 6 ranks
```

One launcher structure, six observation times. The 9mo v9 run (job 751,
`scripts/fstat_proposal/submit_gf_9mo_v9.sh`) is the base; every run follows
its pattern and differs only where the observation time or the parent run
demands (user ruling 2026-10-11).

```
scripts/flagship/
  launcher.sh.in      the shared body (LEVEL 1: every run)
  runs.py             the run table   (LEVEL 2: one run)
  build.py            table + template -> submit_gf_<run>.sh; --check; --set (LEVEL 3)
  submit_gf_3mo.sh    generated, committed, launched as-is
  submit_gf_6mo.sh
  submit_gf_9mo.sh    == the launched 9mo v9 in every line bash executes
  submit_gf_12mo.sh
  submit_gf_18mo.sh
  submit_gf_24mo.sh
  oneoff/             LEVEL 3 outputs (git-ignored)
tests/test_flagship_launchers.py   the guards (see below)
```

## The chain

| run | days | Nt | sig-het stride | edge crop | GB leaves / sub-bands per GPU / RJ chunk | MBHB_IDS (t_c < days + 14 d) | parent |
|---|---|---|---|---|---|---|---|
| 3mo | 90 | 2160 | 60 | 20 | 10000 / 32768 / 65536 | 18 | none |
| 6mo | 180 | 4320 | 120 | 60 | 15000 / 8192 / 32768 | 2,5,16,18 | flagship 3mo |
| 9mo | 270 | 6480 | 180 | 60 | 20000 / 4096 / 16384 | 2,5,7,12,16,18 | the LIVE 6mo v9 (`gf_prod_6mo_v9_4gpu`) |
| 12mo | 360 | 8640 | 240 | 60 | 20000 / 4096 / 16384 | 0,2,3,4,5,7,9,10,12,15,16,18 | 9mo (`gf_prod_9mo_v9`) |
| 18mo | 540 | 12960 | 360 | 90 | 25000 / 2048 / 8192 | + 6, 13, 19 | flagship 12mo |
| 24mo | 720 | 17280 | 480 | 120 | 25000 / 2048 / 8192 | all 20 | flagship 18mo |

`python scripts/flagship/build.py --list` prints the resolved table. Every
rule (grid, stride, crop guard, the two-week MBHB rule, the capacity values'
provenance) is written next to the field it feeds in `runs.py`.

A parented run reads its parent's store for all three warm starts: the GB
warm-start mixture (`GB_WARM_START_COMPONENTS`, auto-built from the parent's
last 300 cold-chain rows on the first launch), the psd + galfor start pin
(`GF_SEED_STORE`, maxlogL cold walker) and the source warm start
(`SOURCE_WARM_START_STORE`, SNR > 10 leaves by catalogue id; the id lists are
the PARENT's `MBHB_IDS`), and the monitor page overlays the parent's final
overlap / noise / foreground figures (`GF_MONITOR_ADD_INFO`). The parent store
must be complete when the child launches.

The 3mo has no parent (the `{{#else}}` branches of `launcher.sh.in`): no GB
warm start, no `gb_search_seed`, no seed store; psd starts at the unequal-arm
reference fit, galfor at the INFLATED 90-d fitted tanh (amp x1.25, fk x1.10,
f_1 off the prior rail); `source_search` runs first, then the FORCED
`noise_search`, then `gb_search_1` with the noise searched once to convergence
at the end of every cycle (as `gb_search_2`), then `full_pe`.

Store names: `gf_prod_<run>_flagship/` (job `gf<run>_flagship`), except the
9mo, which keeps the live run's `gf_prod_9mo_v9/`. The monitor's run identity
(`lisatools/globalfit/monitor/_identity.py`, `_SERIES_TAGS`) knows the tag;
renaming `SERIES` in `runs.py` means adding the new tag there too.

## The three adjustment levels

1. **Every run** -- edit `launcher.sh.in`, then `python scripts/flagship/build.py`.
   The template is bash with `{{TOKENS}}` on the per-run lines and
   `{{#if HAS_PARENT}} ... {{#else}} ... {{#endif}}` around the parent /
   no-parent blocks (the full token list: `build.py::tokens`).
2. **One run** -- edit its `Run` in `runs.py`: a table field, an
   `overrides={"KNOB": "value"}` entry (rewrites that export line in place,
   keeping its `${K:-v}` form), or an `extra_exports=("export NEW=1",)` line
   (lands at the `RUN_EXTRA_EXPORTS` hook after every shared export and the
   waveform preflights). Then rebuild.
3. **One run, once** -- `KNOB=value ./scripts/flagship/submit_gf_<run>.sh`
   for any `${K:-v}` knob (as always), or for a hard-pinned export
   `python scripts/flagship/build.py <run> --set KNOB=value --out scripts/flagship/oneoff/<name>.sh`
   and launch that file. One-offs are marked in their header and never
   committed.

`build.py --check` exits 1 when a committed launcher differs from what the
table + template build (the test suite runs it too).

## Launching

From the LAT root, on the cluster: `./scripts/flagship/submit_gf_<run>.sh`
(a fresh store on the first submit, a resume after; `NGPUS=2` for the 1-node
spot flow; the dispatch table supports 2 or 4 GPUs -- a larger count is a
level-1 edit of the `case "${NGPUS}"` table).

### A child whose parent is still running (the 12mo off the live 9mo)

Three launch-line knobs decide what the child takes from the parent, all
`${K:-v}`, so they go on the line (or into the child's `overrides` in
`runs.py` once decided):

```
GF_SEED_STORE=/shared/data/global_fit_output/gf_prod_9mo_v9/gf_prod_9mo_testing_running_backup_copy.h5 \
GB_WARM_START_LAST_K=<rows> \
./scripts/flagship/submit_gf_12mo.sh
```

* `GF_SEED_STORE` -- while the parent job is WRITING its primary store, point
  the child at the parent's `*_running_backup_copy.h5` (refreshed every
  `BACKUP_ITER` saves): the GB warm-start fit, the psd pin and the source
  warm start all read this one path (`GB_WARM_START_SOURCE_STORE` and
  `SOURCE_WARM_START_STORE` default to it). The 9mo was launched off the live
  6mo this way. Keep the SAME value on every resubmit: the warm-start npz
  records the store it was fitted from.
* `GB_WARM_START_LAST_K` -- the number of the parent's last STORED ROWS the
  GB warm-start mixture is fitted from (x the parent's walkers). Rows, not
  iterations: with `GB_SEARCH_LEGS=1` a search stage stores THREE rows per
  cycle (after `in_model`, `in_model_fstat`, `in_model_removal`); `full_pe`
  stores one per iteration. 300 (the 9mo's value off the 6mo full_pe) means
  100 search cycles.
* The source warm start copies the parent's SNR > 10 leaves at its LAST
  stored row (`SOURCE_WARM_START_SNR_MIN`); the psd pin reads the parent's
  maxlogL cold walker. Galfor stays the hand-set offline estimate (ruling
  2026-09-25: "the galfor pin should come from our estimate"); the parent's
  foreground is NOT taken unless the template's pin block changes.

Before the first launch, on a login node: dry-run the source warm start once
per branch (`python -m lisatools.globalfit.warmstart.sources --store <seed h5>
--branch mbh --ids <the parent's MBHB_IDS>`, then emri / sobbh) -- a NaN SNR
record refuses the launch -- and pre-build the GB warm-start npz if the in-job
build would be slow (the 6mo -> 9mo build took ~45 min in-job; the
`[WARMSTART]` block prints the three commands with this run's values; the
npz must land at `${STORE_DIR}/warmstart/<parent dirname>_refereed.npz`).

## The guards (`tests/test_flagship_launchers.py`)

* DRIFT -- each committed launcher equals `build.py`'s output.
* IDENTITY -- the flagship 9mo == `scripts/fstat_proposal/submit_gf_9mo_v9.sh`
  in every line bash executes (exports, assignments, control flow, heredoc
  preflights, SBATCH directives, the dispatch argv), except three stale
  operator-hint lines listed in the test.
* STRUCTURE -- tokens appear only on the declared per-run lines of the
  template; each run's resolved exports differ from the 9mo's only in the
  declared Tobs / parent / no-parent sets.
* VALUES -- grid, stride, crop guard, MBHB rule, parent chain, the 3mo
  overlay, NGPUS default 4, the V9-30 production defaults everywhere.
* COMPOSITION -- `run_combined_staged.py --print-recipe` under each
  launcher's exports gives `gb_search_seed -> source_search -> gb_search_1 ->
  gb_search_2 -> full_pe` (parented) or `source_search -> noise_search ->
  gb_search_1 -> gb_search_2 -> full_pe` (3mo).

## History

The per-knob comment blocks in `launcher.sh.in` are the 9mo v9's (the 6mo v9
production launcher's, with the 9mo / 1yr deltas). The stacked derivation
headers (9MO-1..9, V9-1..30, V8, V4-V7) were not carried: read them in
`scripts/fstat_proposal/submit_gf_9mo_v9.sh` and `git log`. The old
`derive_*_launcher.py` twins and their tests stay as the record of the
launched 6mo / 1yr / 9mo files.
