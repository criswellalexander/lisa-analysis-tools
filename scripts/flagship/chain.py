#!/usr/bin/env python
'''

Unattended flagship chain (ACCRE): submit each run of the chain in turn,
watch it, and submit the next one when the previous store is complete.

    python scripts/flagship/chain.py start --ngpus 2 --mail-user ADDR   # 6mo -> 24mo
    python scripts/flagship/chain.py status
    python scripts/flagship/chain.py stop

`start` writes the chain state and submits the first WATCHER, a 1-core job on
the CPU `batch` partition (chain_watch.sbatch) that runs `chain.py watch`:

* On start, each watcher queues its own successor
  (`--dependency=afterany:<itself>`). It exits cleanly before its time limit,
  and the successor takes over from the state file. Because a successor is
  always queued, a crashed or killed watcher is replaced too.
* Every poll it checks the current run's job:
  - store complete (`global_fit.iteration >= NUM_ITERATIONS`): advance and
    submit the next run;
  - TIMEOUT: resubmit (the launcher resumes the store), with no limit;
  - CANCELLED: halt the chain;
  - any other end: resubmit up to MAX_RETRIES times per run, then halt.
* On halt it exits 1, so Slurm's FAIL mail goes out. Run jobs mail on END and
  FAIL, set with `scontrol update` right after submission (this Slurm's sbatch
  ignores SBATCH_MAIL_TYPE, and the launchers stay unchanged).

State lives in GF_CHAIN_DIR (default <OUTPUT_ROOT>/flagship_chain): state.json,
chain.log (one line per event), STOP, the watcher logs and each launcher's
submit output.

'''
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runs  # noqa: E402  (the run table: names, parents, store paths)

LAT_ROOT = os.path.dirname(os.path.dirname(HERE))
STATE_DIR = os.environ.get("GF_CHAIN_DIR", os.path.join(runs.OUTPUT_ROOT, "flagship_chain"))
WATCH_SCRIPT = os.path.join(HERE, "chain_watch.sbatch")

MAX_RETRIES = 3          # non-timeout failures resubmitted per run (user ruling 2026-12-18)
MAX_WATCHER_ERRORS = 5   # consecutive crashed polls before the chain halts itself
POLL_S = int(os.environ.get("GF_CHAIN_POLL", "600"))       # seconds between polls
MARGIN_S = int(os.environ.get("GF_CHAIN_MARGIN", "1200"))  # leave this long before the time limit
DEFAULT_NUM_ITERATIONS = 2000

# sacct/squeue states in which the job has not finished yet.
ACTIVE_STATES = {"PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED",
                 "CONFIGURING", "COMPLETING", "STAGE_OUT", "SIGNALING",
                 "REQUEUE_HOLD", "REQUEUE_FED", "SPECIAL_EXIT", "STOPPED"}
# Environment that must not reach a launcher: a SLURM_JOB_ID makes it run the
# job in place (in the watcher), and SBATCH_* / SLURM_* would override its
# own sbatch options. CUDA_VISIBLE_DEVICES belongs to the run's own allocation.
_STRIP_PREFIXES = ("SLURM_", "SBATCH_", "SALLOC_", "SRUN_", "GF_CHAIN_")
_STRIP_KEYS = {"CUDA_VISIBLE_DEVICES", "GF_RUN_HERE", "GF_HERE_PLAN", "GF_LAYOUT_DRY_RUN"}

# Hooks that the tests replace.
_WHO = "cli"   # log label; watch() sets "watcher <jobid>"
_now = time.time
_sleep = time.sleep


def _cmd(argv, **kw):
    '''

    Run a command and capture its output (the one place that calls Slurm).

    Arguments
    ------------------------------
    argv : list of str
    	Command and arguments.
    **kw : dict
    	Extra subprocess.run keywords (env, cwd, timeout).

    Returns
    ------------------------------
    result : subprocess.CompletedProcess
    	Return code, stdout and stderr as text.

    '''
    return subprocess.run(argv, capture_output=True, text=True, **kw)


def _utc():
    '''

    Current UTC time as a compact ISO string.

    Arguments
    ------------------------------
    None

    Returns
    ------------------------------
    stamp : str
    	e.g. 2026-12-18T15:04:05Z.

    '''
    return datetime.datetime.fromtimestamp(_now(), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    '''

    Append one timestamped event line to chain.log and echo it to stdout.

    Arguments
    ------------------------------
    msg : str
    	The event.

    Returns
    ------------------------------
    None

    '''
    line = f"{_utc()} [{_WHO}] {msg}"
    print(line, flush=True)
    with open(os.path.join(STATE_DIR, "chain.log"), "a") as fh:
        fh.write(line + "\n")


def load_state():
    '''

    Read state.json.

    Arguments
    ------------------------------
    None

    Returns
    ------------------------------
    state : dict or None
    	The chain state, or None if no chain was ever started.

    '''
    path = os.path.join(STATE_DIR, "state.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def save_state(state):
    '''

    Write state.json atomically (tmp file, then rename).

    Arguments
    ------------------------------
    state : dict
    	The chain state.

    Returns
    ------------------------------
    None

    '''
    path = os.path.join(STATE_DIR, "state.json")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(state, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def store_path(name):
    '''

    Primary store of a run: <store_dir>/<base_file_name>_testing.h5, the same
    file the child reads as its parent (runs.Parent.seed_store).
    GF_CHAIN_STORE_ROOT replaces OUTPUT_ROOT (rehearsal only).

    Arguments
    ------------------------------
    name : str
    	Run name, e.g. "6mo".

    Returns
    ------------------------------
    path : str
    	Absolute path of the run's primary h5 store.

    '''
    run = runs.RUNS[name]
    store_dir = run.store_dir.rstrip("/")
    root = os.environ.get("GF_CHAIN_STORE_ROOT")
    if root:
        store_dir = os.path.join(root, os.path.basename(store_dir))
    return os.path.join(store_dir, f"{run.base_file_name}_testing.h5")


def launcher_path(name):
    '''

    The run's generated launcher.

    Arguments
    ------------------------------
    name : str
    	Run name.

    Returns
    ------------------------------
    path : str
    	scripts/flagship/submit_gf_<name>.sh.

    '''
    return os.path.join(HERE, f"submit_gf_{name}.sh")


def num_iterations(name, env):
    '''

    NUM_ITERATIONS the run's job will use: the chain's carried value if given,
    else the launcher's `${NUM_ITERATIONS:-N}` default.

    Arguments
    ------------------------------
    name : str
    	Run name.
    env : dict
    	The chain's carried launch-line environment.

    Returns
    ------------------------------
    n_iter : int
    	Iteration count at which the store is complete.

    '''
    if env.get("NUM_ITERATIONS"):
        return int(env["NUM_ITERATIONS"])
    try:
        with open(launcher_path(name)) as fh:
            m = re.search(r"NUM_ITERATIONS=\$\{NUM_ITERATIONS:-(\d+)\}", fh.read())
        return int(m.group(1)) if m else DEFAULT_NUM_ITERATIONS
    except OSError:
        return DEFAULT_NUM_ITERATIONS


def store_iteration(path):
    '''

    Saved iteration count of a store (the `iteration` attribute of its
    `global_fit` group), read-only and without HDF5 file locking.

    Arguments
    ------------------------------
    path : str
    	h5 store path.

    Returns
    ------------------------------
    iteration : int or None
    	Saved iterations, or None if the file is missing or unreadable.

    '''
    if not os.path.exists(path):
        return None
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    try:
        import h5py
        with h5py.File(path, "r") as fh:
            return int(fh["global_fit"].attrs["iteration"])
    except Exception:
        return None


def store_complete(name, env):
    '''

    Whether a run's store has reached its NUM_ITERATIONS.

    Arguments
    ------------------------------
    name : str
    	Run name.
    env : dict
    	The chain's carried launch-line environment.

    Returns
    ------------------------------
    complete : bool
    	True if the store's iteration >= NUM_ITERATIONS.

    '''
    it = store_iteration(store_path(name))
    return it is not None and it >= num_iterations(name, env)


def parent_of(name):
    '''

    The run's parent run name (None for the 3mo).

    Arguments
    ------------------------------
    name : str
    	Run name.

    Returns
    ------------------------------
    parent : str or None
    	Parent run name.

    '''
    parent = runs.RUNS[name].parent
    return parent if isinstance(parent, str) else None


def job_state(job_id):
    '''

    Slurm state of a job: sacct first, squeue if sacct has no record yet.

    Arguments
    ------------------------------
    job_id : str
    	Slurm job id.

    Returns
    ------------------------------
    state : str
    	e.g. RUNNING, TIMEOUT, CANCELLED; "UNKNOWN" if neither knows the job.

    '''
    r = _cmd(["sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "State"])
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if r.returncode == 0 and lines:
        return lines[-1].split()[0].rstrip("+")   # "CANCELLED by 123" -> CANCELLED
    r = _cmd(["squeue", "-h", "-j", str(job_id), "-o", "%T"])
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    return lines[0] if (r.returncode == 0 and lines) else "UNKNOWN"


def job_end_time(job_id):
    '''

    Epoch time at which a running job reaches its time limit (scontrol EndTime).

    Arguments
    ------------------------------
    job_id : str
    	Slurm job id.

    Returns
    ------------------------------
    end : float or None
    	Epoch seconds, or None if it cannot be read.

    '''
    r = _cmd(["scontrol", "show", "job", str(job_id)])
    m = re.search(r"\bEndTime=(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", r.stdout)
    if not m:
        return None
    return time.mktime(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))  # Slurm prints local time


def clean_env(base=None):
    '''

    Copy of the environment with everything removed that would change how a
    launcher dispatches (see _STRIP_PREFIXES / _STRIP_KEYS).

    Arguments
    ------------------------------
    base : dict or None
    	Environment to clean. (Default: os.environ)

    Returns
    ------------------------------
    env : dict
    	The cleaned environment.

    '''
    base = os.environ if base is None else base
    return {k: v for k, v in base.items()
            if not k.startswith(_STRIP_PREFIXES) and k not in _STRIP_KEYS}


def submit_watcher(state, after=None):
    '''

    Submit a watcher job (chain_watch.sbatch). It gets only HOME/USER and the
    chain's own knobs; the job's login shell builds the rest of its
    environment, so the caller's shell cannot leak into the runs.

    Arguments
    ------------------------------
    state : dict
    	The chain state (for mail_user).
    after : str or None
    	Job id the new watcher waits for (afterany). (Default: None)

    Returns
    ------------------------------
    job_id : str or None
    	The new watcher's job id, or None if sbatch failed.

    '''
    keep = {k: v for k, v in os.environ.items()
            if k.startswith("GF_CHAIN_") and k not in ("GF_CHAIN_DIR", "GF_CHAIN_PY")}
    keep.update(GF_CHAIN_DIR=STATE_DIR, GF_CHAIN_PY=os.path.abspath(__file__))
    for k in ("HOME", "USER", "LOGNAME"):
        if os.environ.get(k):
            keep[k] = os.environ[k]
    argv = ["sbatch", "--parsable", f"--output={STATE_DIR}/watch_%j.log",
            "--export=" + ",".join(f"{k}={v}" for k, v in sorted(keep.items()))]
    if os.environ.get("GF_CHAIN_WATCH_TIME"):     # rehearsal: a short watcher limit
        argv.append(f"--time={os.environ['GF_CHAIN_WATCH_TIME']}")
    if after:
        argv.append(f"--dependency=afterany:{after}")
    if state.get("mail_user"):
        argv.append(f"--mail-user={state['mail_user']}")
    argv.append(WATCH_SCRIPT)
    r = _cmd(argv, env=clean_env())
    if r.returncode != 0:
        log(f"watcher submit FAILED: {r.stderr.strip()}")
        return None
    return r.stdout.strip().split(";")[0]


def submit_run(state, name):
    '''

    Submit (or resubmit, which resumes) one run through its launcher, with the
    chain's NGPUS / carried env / mail settings. The launcher's output is kept
    in submit_<name>_<UTC>.log.

    Arguments
    ------------------------------
    state : dict
    	The chain state.
    name : str
    	Run name.

    Returns
    ------------------------------
    job_id : str or None
    	The run job's id, or None if the submit failed.

    '''
    env = clean_env()
    env.update(state.get("env", {}))
    env["NGPUS"] = str(state["ngpus"])
    stub = os.environ.get("GF_CHAIN_LAUNCHER_STUB")   # rehearsal: fake runs
    argv = [stub, name] if stub else ["bash", launcher_path(name)]
    try:
        r = _cmd(argv, env=env, cwd=LAT_ROOT, timeout=3600)
        out, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = f"{e}", -1
    with open(os.path.join(STATE_DIR, f"submit_{name}_{_utc()}.log"), "w") as fh:
        fh.write(out)
    m = re.search(r"Submitted batch job (\d+)", out)
    if not m:
        log(f"{name}: launcher submit FAILED (rc={rc}); see submit_{name}_*.log")
        return None
    if rc != 0:   # a job exists: track it rather than submit a duplicate
        log(f"{name}: launcher exited {rc} after submitting job {m.group(1)}; tracking it")
    set_mail(state, m.group(1))
    return m.group(1)


def set_mail(state, job_id):
    '''

    Turn on END,FAIL mail for a submitted run job (scontrol update; works on a
    pending job, which a just-submitted run is).

    Arguments
    ------------------------------
    state : dict
    	The chain state (for mail_user).
    job_id : str
    	The run job's id.

    Returns
    ------------------------------
    ok : bool
    	Whether scontrol accepted the update.

    '''
    argv = ["scontrol", "update", f"JobId={job_id}", "MailType=END,FAIL"]
    if state.get("mail_user"):
        argv.append(f"MailUser={state['mail_user']}")
    r = _cmd(argv)
    if r.returncode != 0:
        log(f"job {job_id}: could not set mail ({r.stderr.strip()}); the run continues without it")
    return r.returncode == 0


def _halt(state, reason):
    '''

    Mark the chain halted.

    Arguments
    ------------------------------
    state : dict
    	The chain state (modified).
    reason : str
    	Why it stopped.

    Returns
    ------------------------------
    exit_code : int
    	1 (the watcher's exit code, so Slurm mails FAIL).

    '''
    state["status"] = "halted"
    state["reason"] = reason
    log(f"HALT: {reason}")
    return 1


def _resubmit(state, name, why):
    '''

    Submit the run (again) and record the job; a failed submit uses a retry.

    Arguments
    ------------------------------
    state : dict
    	The chain state (modified).
    name : str
    	Run name.
    why : str
    	Reason, for the log.

    Returns
    ------------------------------
    exit_code : int or None
    	1 if the retries ran out on a failed submit, else None (keep watching).

    '''
    pr = state["per_run"][name]
    job = submit_run(state, name)
    if job is None:
        if pr["retries"] >= MAX_RETRIES:
            return _halt(state, f"{name}: submit failed and {MAX_RETRIES} retries are used up")
        pr["retries"] += 1
        log(f"{name}: submit failed; retry {pr['retries']}/{MAX_RETRIES} next poll")
        pr["submit_failed"] = True
        return None
    pr["submit_failed"] = False
    pr["jobs"].append(job)
    log(f"{name}: submitted job {job} ({why}; NGPUS={state['ngpus']})")
    return None


def step(state):
    '''

    One poll of the chain: act on the current run's job.

    Arguments
    ------------------------------
    state : dict
    	The chain state (modified in place).

    Returns
    ------------------------------
    exit_code : int or None
    	None to keep watching; 0 when the chain is done; 1 when it halted.

    '''
    while True:   # loops only to advance straight to the next run
        if state["index"] >= len(state["runs"]):
            state["status"] = "done"
            log("chain DONE: every run's store is complete")
            return 0
        name = state["runs"][state["index"]]
        pr = state["per_run"][name]
        env = state.get("env", {})

        if not pr["jobs"] or pr.get("submit_failed"):
            if store_complete(name, env):
                pr["outcome"] = "complete"
                log(f"{name}: store already complete; advancing")
                state["index"] += 1
                continue
            parent = parent_of(name)
            if parent and not store_complete(parent, env):
                return _halt(state, f"{name}: parent {parent} store is not complete "
                                    f"({store_path(parent)})")
            return _resubmit(state, name, "first submit" if not pr["jobs"] else "retry")

        job = pr["jobs"][-1]
        st = job_state(job)
        if st in ACTIVE_STATES:
            return None
        if st == "UNKNOWN":
            log(f"{name}: job {job} unknown to sacct and squeue; waiting")
            return None

        if store_complete(name, env):
            pr["outcome"] = "complete"
            log(f"{name}: job {job} ended {st}; store COMPLETE "
                f"({num_iterations(name, env)} iterations)")
            state["index"] += 1
            continue
        it = store_iteration(store_path(name))
        if st == "CANCELLED":
            return _halt(state, f"{name}: job {job} was CANCELLED (store at iteration {it})")
        if st == "TIMEOUT":
            pr["timeouts"] += 1
            return _resubmit(state, name, f"job {job} TIMEOUT #{pr['timeouts']} at iteration {it}; resuming")
        if pr["retries"] >= MAX_RETRIES:
            return _halt(state, f"{name}: job {job} ended {st} at iteration {it}; "
                                f"{MAX_RETRIES} retries are used up")
        pr["retries"] += 1
        return _resubmit(state, name, f"job {job} ended {st} at iteration {it}; "
                                      f"retry {pr['retries']}/{MAX_RETRIES}, resuming")


def watch():
    '''

    The watcher job's loop: queue a successor, then poll until the chain ends,
    STOP appears, or this job nears its time limit.

    Arguments
    ------------------------------
    None

    Returns
    ------------------------------
    exit_code : int
    	0 on handover / done / stop, 1 on halt.

    '''
    global _WHO
    me = os.environ.get("SLURM_JOB_ID")
    _WHO = f"watcher {me}"
    state = load_state()
    if state is None or state.get("status") != "running":
        print(f"chain is not running ({None if state is None else state.get('status')}); exiting")
        return 0
    state["watcher"] = {"current": me, "successor": submit_watcher(state, after=me)}
    save_state(state)
    log(f"watcher up; successor {state['watcher']['successor']} queued (afterany:{me})")
    end = job_end_time(me) if me else None

    def finish(rc):
        succ = state["watcher"].get("successor")
        if succ:
            _cmd(["scancel", succ])
        save_state(state)
        return rc

    while True:
        if os.path.exists(os.path.join(STATE_DIR, "STOP")):
            state["status"] = "stopped"
            log("STOP file found; watcher exiting, successor cancelled (run jobs untouched)")
            return finish(0)
        try:
            rc = step(state)
            state["watcher_errors"] = 0
        except Exception:
            state["watcher_errors"] = state.get("watcher_errors", 0) + 1
            log(f"watcher error {state['watcher_errors']}/{MAX_WATCHER_ERRORS}:\n{traceback.format_exc()}")
            rc = (_halt(state, "repeated watcher errors")
                  if state["watcher_errors"] >= MAX_WATCHER_ERRORS else None)
        save_state(state)
        if rc is not None:
            return finish(rc)
        if end is not None and end - _now() < MARGIN_S + POLL_S:
            log(f"near this watcher's time limit; handing over to {state['watcher']['successor']}")
            return 0
        _sleep(POLL_S)


def start(args):
    '''

    Create the chain state and submit the first watcher.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	ngpus, from_run, to_run, env (list of K=V), mail_user.

    Returns
    ------------------------------
    exit_code : int
    	0 if the watcher was submitted, 2 on a refusal.

    '''
    os.makedirs(STATE_DIR, exist_ok=True)
    old = load_state()
    if old is not None and old.get("status") == "running":
        print(f"REFUSING: a chain is already running (state {STATE_DIR}/state.json); "
              f"`chain.py stop` first")
        return 2
    if args.ngpus not in (2, 4, 8):
        print("REFUSING: --ngpus must be 2, 4 or 8")
        return 2
    names = list(runs.RUNS)
    if args.from_run not in names or args.to_run not in names \
            or names.index(args.from_run) > names.index(args.to_run):
        print(f"REFUSING: --from/--to must be runs in order: {names}")
        return 2
    env = {}
    for kv in args.env:
        if "=" not in kv:
            print(f"REFUSING: --env {kv!r} is not KEY=VALUE")
            return 2
        k, v = kv.split("=", 1)
        env[k] = v
    if "NGPUS" in env:
        print("REFUSING: give NGPUS with --ngpus, not --env")
        return 2
    chain = names[names.index(args.from_run):names.index(args.to_run) + 1]
    parent = parent_of(chain[0])
    if parent and not store_complete(parent, env):
        print(f"REFUSING: {chain[0]}'s parent {parent} is not complete: {store_path(parent)} "
              f"(iteration {store_iteration(store_path(parent))}, "
              f"need {num_iterations(parent, env)})")
        return 2
    if old is not None:   # keep the previous chain's record
        os.replace(os.path.join(STATE_DIR, "state.json"),
                   os.path.join(STATE_DIR, f"state_{_utc()}.json"))
    stop_file = os.path.join(STATE_DIR, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)
    state = {"status": "running", "runs": chain, "index": 0, "ngpus": args.ngpus,
             "env": env, "mail_user": args.mail_user, "created": _utc(),
             "per_run": {n: {"jobs": [], "retries": 0, "timeouts": 0, "outcome": None}
                         for n in chain},
             "watcher": {"current": None, "successor": None}, "watcher_errors": 0}
    save_state(state)
    log(f"chain started: {' -> '.join(chain)}; NGPUS={args.ngpus}; env={env}; "
        f"mail_user={'set' if args.mail_user else 'Slurm default'}")
    job = submit_watcher(state)
    if job is None:
        state["status"] = "halted"
        save_state(state)
        print("watcher submit failed; see chain.log")
        return 1
    state["watcher"]["successor"] = job
    save_state(state)
    log(f"first watcher submitted: job {job}")
    print(f"Chain started. Watcher job {job}. State: {STATE_DIR}")
    return 0


def status(args):
    '''

    Print the chain's position, jobs and recent events.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	lines (number of chain.log lines to show).

    Returns
    ------------------------------
    exit_code : int
    	0, or 1 if there is no chain.

    '''
    state = load_state()
    if state is None:
        print(f"no chain in {STATE_DIR}")
        return 1
    print(f"status {state['status']}" + (f" ({state['reason']})" if state.get("reason") else "")
          + f" | NGPUS={state['ngpus']} env={state.get('env')} | started {state['created']}")
    for i, n in enumerate(state["runs"]):
        pr = state["per_run"][n]
        mark = ">" if i == state["index"] and state["status"] == "running" else " "
        jobs = pr["jobs"]
        st = job_state(jobs[-1]) if jobs else "-"
        it = store_iteration(store_path(n))
        print(f" {mark} {n:5s} jobs={','.join(jobs) or '-'} last={st} retries={pr['retries']} "
              f"timeouts={pr['timeouts']} store_iter={it}/{num_iterations(n, state.get('env', {}))} "
              f"outcome={pr['outcome']}")
    w = state.get("watcher", {})
    for role in ("current", "successor"):
        if w.get(role):
            print(f"   watcher {role}: {w[role]} {job_state(w[role])}")
    path = os.path.join(STATE_DIR, "chain.log")
    if os.path.exists(path):
        with open(path) as fh:
            tail = fh.readlines()[-args.lines:]
        print("--- chain.log")
        print("".join(tail), end="")
    return 0


def stop(args):
    '''

    Stop the chain: write STOP and cancel the watcher jobs. Run jobs are left
    running; their scancel line is printed.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	Unused.

    Returns
    ------------------------------
    exit_code : int
    	0, or 1 if there is no chain.

    '''
    state = load_state()
    if state is None:
        print(f"no chain in {STATE_DIR}")
        return 1
    open(os.path.join(STATE_DIR, "STOP"), "w").close()
    w = state.get("watcher", {})
    for j in (w.get("current"), w.get("successor")):
        if j:
            _cmd(["scancel", j])
    if state["status"] == "running":
        state["status"] = "stopped"
    save_state(state)
    log("chain STOPPED by chain.py stop; watcher jobs cancelled")
    if state["index"] < len(state["runs"]):
        jobs = state["per_run"][state["runs"][state["index"]]]["jobs"]
        if jobs:
            print(f"The current run job is untouched; to cancel it too: scancel {jobs[-1]}")
    return 0


def main(argv=None):
    '''

    Command-line entry point.

    Arguments
    ------------------------------
    argv : list of str or None
    	Arguments. (Default: sys.argv[1:])

    Returns
    ------------------------------
    exit_code : int
    	The subcommand's exit code.

    '''
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="create the chain and submit the first watcher")
    s.add_argument("--ngpus", type=int, required=True, help="GPUs per run job (2, 4 or 8)")
    s.add_argument("--from", dest="from_run", default="6mo", help="first run (default 6mo)")
    s.add_argument("--to", dest="to_run", default="24mo", help="last run (default 24mo)")
    s.add_argument("--env", action="append", default=[], metavar="K=V",
                   help="launch-line knob for every run, e.g. WALLTIME=150:00:00 (repeatable)")
    s.add_argument("--mail-user", default=None, help="address for Slurm mail")
    st = sub.add_parser("status", help="show the chain")
    st.add_argument("-n", "--lines", type=int, default=15, help="chain.log lines to show")
    sub.add_parser("stop", help="stop the chain (run jobs are left running)")
    sub.add_parser("watch", help="the watcher job's loop (run by chain_watch.sbatch)")
    a = p.parse_args(argv)
    if a.cmd == "watch":
        return watch()
    return {"start": start, "status": status, "stop": stop}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
