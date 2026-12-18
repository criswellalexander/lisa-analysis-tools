"""The unattended flagship chain (scripts/flagship/chain.py), with Slurm faked.

Every Slurm call goes through ``chain._cmd``; ``FakeSlurm`` answers sbatch /
sacct / squeue / scontrol / scancel and the launcher calls, and the stores are
tiny h5 files carrying only ``global_fit.attrs["iteration"]``.
"""

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest

import h5py

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "flagship_chain", os.path.join(_HERE, "..", "scripts", "flagship", "chain.py"))
chain = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chain)


class FakeSlurm:
    '''

    Stand-in for ``chain._cmd``: records every call and answers like Slurm.

    Arguments
    ------------------------------
    None

    Returns
    ------------------------------
    None

    '''

    def __init__(self):
        self.next_id = 1000
        self.states = {}          # job id -> sacct state
        self.calls = []           # (argv, env)
        self.launches = []        # (run name, env) for each launcher call
        self.cancelled = []
        self.mail = []            # scontrol update arguments
        self.launch_fails = 0     # this many next launcher calls fail
        self.launch_rc = 0        # launcher exit code after a successful submit
        self.end_time = "2099-01-01T00:00:00"

    def _new(self, state="PENDING"):
        self.next_id += 1
        self.states[str(self.next_id)] = state
        return str(self.next_id)

    def __call__(self, argv, **kw):
        '''

        Answer one command.

        Arguments
        ------------------------------
        argv : list of str
        	The command.
        **kw : dict
        	subprocess.run keywords (env recorded).

        Returns
        ------------------------------
        result : subprocess.CompletedProcess
        	Faked output.

        '''
        self.calls.append((list(argv), kw.get("env")))
        ok = lambda out="": subprocess.CompletedProcess(argv, 0, out, "")
        if argv[0] == "bash" and argv[1].endswith(".sh"):     # a run launcher
            name = os.path.basename(argv[1])[len("submit_gf_"):-len(".sh")]
            self.launches.append((name, kw.get("env")))
            if self.launch_rc:            # exits non-zero AFTER submitting
                return subprocess.CompletedProcess(
                    argv, self.launch_rc, f"Submitted batch job {self._new()}\n", "")
            if self.launch_fails:
                self.launch_fails -= 1
                return subprocess.CompletedProcess(argv, 1, "", "sbatch: error")
            return ok(f"[SUBMIT] ...\nSubmitted batch job {self._new()}\n")
        if argv[0] == "sbatch":                                # a watcher
            return ok(self._new() + "\n")
        if argv[0] == "sacct":
            return ok(self.states.get(argv[2], "") + "\n")
        if argv[0] == "squeue":
            return ok("")
        if argv[:2] == ["scontrol", "update"]:
            self.mail.append(argv[2:])
            return ok()
        if argv[0] == "scontrol":
            return ok(f"JobId={argv[3]} EndTime={self.end_time} Deadline=N/A\n")
        if argv[0] == "scancel":
            self.cancelled.append(argv[1])
            return ok()
        raise AssertionError(f"unexpected command {argv}")


class ChainTest(unittest.TestCase):
    '''

    The chain's state machine and its start / stop commands.

    Arguments
    ------------------------------
    None

    Returns
    ------------------------------
    None

    '''

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state_dir = os.path.join(self.tmp.name, "chain")
        os.makedirs(self.state_dir)
        self.slurm = FakeSlurm()
        self._saved = (chain.STATE_DIR, chain._cmd, chain._sleep, chain._now)
        chain.STATE_DIR, chain._cmd = self.state_dir, self.slurm
        self.addCleanup(self._restore)
        self._env = dict(os.environ)
        self.addCleanup(self._restore_env)
        os.environ["GF_CHAIN_STORE_ROOT"] = os.path.join(self.tmp.name, "stores")
        os.environ.pop("GF_CHAIN_LAUNCHER_STUB", None)
        os.environ["SLURM_JOB_ID"] = "77"
        os.environ["SLURM_CPUS_PER_TASK"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        self.store("3mo", 2000)

    def _restore(self):
        chain.STATE_DIR, chain._cmd, chain._sleep, chain._now = self._saved

    def _restore_env(self):
        os.environ.clear()
        os.environ.update(self._env)

    def store(self, name, iteration):
        '''

        Write a fake store at a run's iteration.

        Arguments
        ------------------------------
        name : str
        	Run name.
        iteration : int
        	Saved iterations.

        Returns
        ------------------------------
        None

        '''
        path = chain.store_path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with h5py.File(path, "w") as fh:
            fh.create_group("global_fit").attrs["iteration"] = iteration

    def started(self, runs=("6mo", "9mo"), **kw):
        '''

        A running chain state, as `start` writes it.

        Arguments
        ------------------------------
        runs : tuple of str
        	The chain. (Default: ("6mo", "9mo"))
        **kw : dict
        	State fields to override.

        Returns
        ------------------------------
        state : dict
        	The state.

        '''
        st = {"status": "running", "runs": list(runs), "index": 0, "ngpus": 2,
              "env": {}, "mail_user": "someone@example.org", "created": "t",
              "per_run": {n: {"jobs": [], "retries": 0, "timeouts": 0, "outcome": None}
                          for n in runs},
              "watcher": {"current": None, "successor": None}, "watcher_errors": 0}
        st.update(kw)
        return st

    def test_submits_then_advances_on_a_complete_store(self):
        '''

        First poll submits the 6mo; once its job ends with a complete store
        the same poll submits the 9mo; the 9mo's completion ends the chain.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        st = self.started()
        self.assertIsNone(chain.step(st))
        j6 = st["per_run"]["6mo"]["jobs"][-1]
        self.slurm.states[j6] = "RUNNING"
        self.assertIsNone(chain.step(st))
        self.assertEqual(len(self.slurm.launches), 1)
        self.slurm.states[j6] = "COMPLETED"
        self.store("6mo", 2000)
        self.assertIsNone(chain.step(st))
        self.assertEqual(st["index"], 1)
        self.assertEqual(st["per_run"]["6mo"]["outcome"], "complete")
        self.assertEqual([n for n, _ in self.slurm.launches], ["6mo", "9mo"])
        j9 = st["per_run"]["9mo"]["jobs"][-1]
        self.slurm.states[j9] = "COMPLETED"
        self.store("9mo", 2000)
        self.assertEqual(chain.step(st), 0)
        self.assertEqual(st["status"], "done")

    def test_timeout_resubmits_without_using_a_retry(self):
        '''

        A TIMEOUT before NUM_ITERATIONS resubmits every time and never uses a retry.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        st = self.started()
        chain.step(st)
        for k in range(5):
            self.store("6mo", 100 * (k + 1))
            self.slurm.states[st["per_run"]["6mo"]["jobs"][-1]] = "TIMEOUT"
            self.assertIsNone(chain.step(st))
        pr = st["per_run"]["6mo"]
        self.assertEqual((pr["timeouts"], pr["retries"], len(pr["jobs"])), (5, 0, 6))

    def test_failures_retry_three_times_then_halt(self):
        '''

        FAILED / OUT_OF_MEMORY / NODE_FAIL are resubmitted 3 times; the 4th
        failure halts (exit 1). COMPLETED with an incomplete store is a failure.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        st = self.started()
        chain.step(st)
        self.store("6mo", 10)
        for k, bad in enumerate(("FAILED", "OUT_OF_MEMORY", "COMPLETED")):
            self.slurm.states[st["per_run"]["6mo"]["jobs"][-1]] = bad
            self.assertIsNone(chain.step(st))
            self.assertEqual(st["per_run"]["6mo"]["retries"], k + 1)
        self.slurm.states[st["per_run"]["6mo"]["jobs"][-1]] = "NODE_FAIL"
        self.assertEqual(chain.step(st), 1)
        self.assertEqual(st["status"], "halted")
        self.assertEqual(len(st["per_run"]["6mo"]["jobs"]), 4)

    def test_cancelled_halts(self):
        '''

        A cancelled run job halts the chain (someone cancelled it on purpose).

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        st = self.started()
        chain.step(st)
        self.slurm.states[st["per_run"]["6mo"]["jobs"][-1]] = "CANCELLED by 123"
        self.assertEqual(chain.step(st), 1)
        self.assertIn("CANCELLED", st["reason"])

    def test_incomplete_parent_halts_and_complete_run_is_skipped(self):
        '''

        A run whose parent store is short of NUM_ITERATIONS is never submitted;
        a run whose own store is already complete is skipped.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        self.store("3mo", 1999)
        st = self.started()
        self.assertEqual(chain.step(st), 1)
        self.assertEqual(self.slurm.launches, [])
        self.store("3mo", 2000)
        self.store("6mo", 2000)
        st = self.started()
        self.assertIsNone(chain.step(st))
        self.assertEqual([n for n, _ in self.slurm.launches], ["9mo"])

    def test_submit_environment(self):
        '''

        The launcher sees no SLURM_* / CUDA_VISIBLE_DEVICES (else it would run
        in place), and gets NGPUS and the carried env; the job then gets END,FAIL mail.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        st = self.started(env={"WALLTIME": "150:00:00"}, ngpus=4)
        chain.step(st)
        _, env = self.slurm.launches[0]
        self.assertFalse([k for k in env if k.startswith(("SLURM_", "GF_CHAIN_"))])
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertEqual((env["NGPUS"], env["WALLTIME"]), ("4", "150:00:00"))
        job = st["per_run"]["6mo"]["jobs"][-1]
        self.assertEqual(self.slurm.mail, [[f"JobId={job}", "MailType=END,FAIL",
                                            "MailUser=someone@example.org"]])

    def test_failed_submit_uses_a_retry(self):
        '''

        A launcher that does not submit counts as a retry and is tried again
        next poll; past 3 the chain halts.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        st = self.started()
        self.slurm.launch_fails = 1
        self.assertIsNone(chain.step(st))
        self.assertEqual(st["per_run"]["6mo"]["retries"], 1)
        self.assertIsNone(chain.step(st))
        self.assertEqual(len(st["per_run"]["6mo"]["jobs"]), 1)
        self.slurm.states[st["per_run"]["6mo"]["jobs"][-1]] = "FAILED"
        self.slurm.launch_fails = 10
        self.assertEqual([chain.step(st), chain.step(st)], [None, 1])   # retries 2, 3, then halt

    def test_a_printed_job_id_is_tracked_even_on_a_nonzero_exit(self):
        '''

        A launcher that printed "Submitted batch job N" but exited non-zero
        has a job in the queue: track it, never submit a duplicate.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        st = self.started()
        self.slurm.launch_rc = 1
        self.assertIsNone(chain.step(st))
        pr = st["per_run"]["6mo"]
        self.assertEqual((len(pr["jobs"]), pr["retries"]), (1, 0))
        self.assertIsNone(chain.step(st))
        self.assertEqual(len(self.slurm.launches), 1)

    def test_watch_queues_successor_and_hands_over_before_the_limit(self):
        '''

        The watcher queues an afterany successor, and returns 0 (without
        cancelling it) once its own time limit is within the margin.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        chain.save_state(self.started())
        self.slurm.end_time = "2030-01-01T01:00:00"
        clock = [chain.time.mktime(chain.time.strptime("2030-01-01T00:00:00", "%Y-%m-%dT%H:%M:%S"))]
        chain._now = lambda: clock[0]
        chain._sleep = lambda s: clock.__setitem__(0, clock[0] + s)
        self.assertEqual(chain.watch(), 0)
        sb = [a for a, _ in self.slurm.calls if a[0] == "sbatch"]
        self.assertEqual(len(sb), 1)
        self.assertIn("--dependency=afterany:77", sb[0])
        self.assertIn("--mail-user=someone@example.org", sb[0])
        self.assertEqual(self.slurm.cancelled, [])
        st = chain.load_state()
        self.assertEqual(st["watcher"]["current"], "77")
        self.assertEqual(len(st["per_run"]["6mo"]["jobs"]), 1)   # polled before leaving

    def test_watch_stop_file_and_halt_cancel_the_successor(self):
        '''

        STOP ends the watcher with 0, a halt with 1; both cancel the successor.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        chain.save_state(self.started())
        open(os.path.join(self.state_dir, "STOP"), "w").close()
        self.assertEqual(chain.watch(), 0)
        self.assertEqual(chain.load_state()["status"], "stopped")
        self.assertEqual(len(self.slurm.cancelled), 1)
        os.remove(os.path.join(self.state_dir, "STOP"))
        self.store("3mo", 5)
        chain.save_state(self.started())
        self.assertEqual(chain.watch(), 1)
        self.assertEqual(len(self.slurm.cancelled), 2)

    def test_start_refusals_and_state(self):
        '''

        start refuses bad NGPUS, an incomplete parent and a second running
        chain; otherwise it writes the state and submits one watcher.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        self.assertEqual(chain.main(["start", "--ngpus", "3"]), 2)
        self.store("3mo", 10)
        self.assertEqual(chain.main(["start", "--ngpus", "2"]), 2)
        self.store("3mo", 2000)
        self.assertEqual(chain.main(["start", "--ngpus", "2", "--env", "WALLTIME=1:00:00"]), 0)
        with open(os.path.join(self.state_dir, "state.json")) as fh:
            st = json.load(fh)
        self.assertEqual(st["runs"], ["6mo", "9mo", "12mo", "18mo", "24mo"])
        self.assertEqual((st["ngpus"], st["env"]), (2, {"WALLTIME": "1:00:00"}))
        self.assertEqual(chain.main(["start", "--ngpus", "2"]), 2)
        self.assertEqual(chain.main(["stop"]), 0)
        self.assertEqual(chain.main(["start", "--ngpus", "4", "--from", "9mo", "--to", "12mo"]), 2)


if __name__ == "__main__":
    unittest.main()
