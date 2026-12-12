import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

from freepipe import BudgetExhausted, FatalError, Pipeline, RunLocked, StepFailed
from freepipe.checkpoint import FAILED, OK, PENDING, SKIPPED
from freepipe.ladder import Attempt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def run_(self, rid="r1", **kw):
        return Pipeline(rid, self.root, **kw)

    def test_unit_memoises_across_instances(self):
        calls = []
        v = self.run_().unit("a", lambda: calls.append(1) or {"x": 1})
        v2 = self.run_().unit("a", lambda: calls.append(1) or {"x": 2})
        self.assertEqual((v, v2, len(calls)), ({"x": 1}, {"x": 1}, 1))

    def test_corrupt_result_file_is_redone(self):
        run = self.run_()
        run.unit("a", lambda: 1)
        with open(run._unit_path("a"), "w") as fh:
            fh.write('{"key": "a", "status": "o')  # torn write
        self.assertEqual(self.run_().unit("a", lambda: 2), 2)

    def test_validation_gates_resume(self):
        schema = {"type": "object", "required": ["score"]}
        run = self.run_()
        run.put("a", {"nope": 1})
        self.assertFalse(run.is_done("a", schema))
        self.assertEqual(run.unit("a", lambda: {"score": 1}, validate_result=schema), {"score": 1})

    def test_invalid_fresh_result_marks_failed(self):
        run = self.run_(validate_result={"type": "integer"})
        with self.assertRaises(ValueError):
            run.unit("a", lambda: "str")
        self.assertEqual(run.status("a"), FAILED)

    def test_status_values(self):
        run = self.run_()
        self.assertEqual(run.status("x"), PENDING)
        run.unit("ok", lambda: 1)
        with self.assertRaises(RuntimeError):
            run.unit("bad", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        run.skip("s", "not needed")
        self.assertEqual([run.status(k) for k in ("ok", "bad", "s")], [OK, FAILED, SKIPPED])
        self.assertIn("boom", self.run_().state["units"]["bad"]["error"])

    def test_map_skips_done_and_retries_failed(self):
        run = self.run_()
        seen = []

        def fn(x):
            seen.append(x)
            if x == "bad" and len(seen) < 3:
                raise StepFailed("nope")
            return x.upper()
        items = ["a", "bad", "c"]
        s1 = run.map(items, fn)
        self.assertEqual((s1.ok, s1.failed, s1.complete), (2, 1, False))
        s2 = self.run_().map(items, fn)
        self.assertEqual((s2.ok, s2.failed, s2.processed_now, s2.complete), (3, 0, 1, True))
        self.assertEqual(seen, ["a", "bad", "c", "bad"])

    def test_map_batch_size_and_resume(self):
        items = [f"u{i}" for i in range(7)]
        s = self.run_().map(items, lambda x: x, batch_size=3)
        self.assertEqual((s.ok, s.pending, s.stopped), (3, 4, "batch_limit"))
        s = self.run_().map(items, lambda x: x, batch_size=10)
        self.assertEqual((s.ok, s.pending, s.stopped, s.complete), (7, 0, None, True))

    def test_map_max_runtime_stops_cleanly(self):
        items = [f"u{i}" for i in range(20)]
        s = self.run_().map(items, lambda x: time.sleep(0.05) or x, max_runtime=0.2)
        self.assertEqual(s.stopped, "max_runtime")
        self.assertTrue(0 < s.ok < 20)
        s = self.run_().map(items, lambda x: x)
        self.assertTrue(s.complete)

    def test_map_budget_stops_and_leaves_unit_pending(self):
        def fn(x):
            if x == "b":
                raise BudgetExhausted("daily")
            return x
        run = self.run_()
        s = run.map(["a", "b", "c"], fn)
        self.assertEqual((s.stopped, s.ok, s.pending, s.failed), ("budget", 1, 2, 0))

    def test_map_fatal_reraises_after_saving(self):
        def fn(x):
            raise FatalError("auth")
        run = self.run_()
        with self.assertRaises(FatalError):
            run.map(["a"], fn)
        self.assertEqual(run.status("a"), PENDING)

    def test_map_dict_items_default_key_stable(self):
        run = self.run_()
        run.map([{"id": 1}, {"id": 2}], lambda d: d["id"])
        s = self.run_().map([{"id": 1}, {"id": 2}], lambda d: 1 / 0)
        self.assertEqual((s.ok, s.processed_now), (2, 0))

    def test_once_marker(self):
        run = self.run_()
        posted = []
        run.once("posted", lambda: posted.append(1))
        run.once("posted", lambda: posted.append(1))
        self.assertEqual(len(posted), 1)
        self.assertTrue(self.run_().marker_done("posted"))
        self.assertIsNotNone(self.run_().done_marker("posted"))

    def test_once_interrupted_policy(self):
        run = self.run_()

        def dies():
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            run.once("post", dies)
        self.assertFalse(run.marker_done("post"))
        self.assertEqual(self.run_().once("post", lambda: "again"), "again")  # retry policy
        run2 = self.run_("r2")
        with self.assertRaises(KeyboardInterrupt):
            run2.once("post", dies)
        self.assertIsNone(self.run_("r2").once("post", lambda: "x", if_interrupted="skip"))

    def test_lock_blocks_second_runner(self):
        with self.run_():
            with self.assertRaises(RunLocked):
                with self.run_():
                    pass
        with self.run_():
            pass

    def test_events_and_summary(self):
        run = self.run_()
        mk = lambda n, m, err, **kw: Attempt(n=n, model=m, error_class=err, latency=1.0,
                                             prompt_tokens=10, completion_tokens=5, reasoning_tokens=2, **kw)
        for a in (mk(1, "m1", "server"), mk(2, "m1", None), mk(1, "m2", "empty"), mk(2, "m2", None)):
            run.record_attempt(a)
        run.unit("u", lambda: 1)
        with open(run.events_path, "a") as fh:
            fh.write('{"kind": "call", "tor')  # torn final line is tolerated
        s = self.run_().summary()
        self.assertEqual((s["calls"], s["failures_by_class"]), (4, {"server": 1, "empty": 1}))
        self.assertEqual(s["tokens"]["prompt_tokens"], 40)
        self.assertEqual(s["per_model"]["m1"], {"calls": 2, "ok": 1, "success_rate": 0.5})
        self.assertEqual(s["units"], {"ok": 1})
        self.assertIn("calls=4", run.summary_line())

    def test_results_collects_valid_units(self):
        run = self.run_()
        run.map(["a", "b"], lambda x: x * 2)
        self.assertEqual(run.results(), {"a": "aa", "b": "bb"})

    def test_atomic_write_leaves_no_tmp_files(self):
        run = self.run_()
        run.map([str(i) for i in range(5)], lambda x: x)
        leftovers = [f for d, _, fs in os.walk(run.dir) for f in fs if f.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_kill_midrun_and_resume(self):
        """Hard-kill (SIGKILL) a worker mid-run, rerun, and check no completed unit is redone."""
        script = textwrap.dedent(f"""
            import sys, time
            sys.path.insert(0, {ROOT!r})
            from freepipe import Pipeline
            run = Pipeline("crash", {self.root!r})
            log = open({os.path.join(self.root, "executed.log")!r}, "a", buffering=1)
            def fn(x):
                log.write(x + "\\n"); time.sleep(0.15); return x.upper()
            run.map([f"u{{i}}" for i in range(20)], fn)
            print("FINISHED")
        """)
        proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.DEVNULL)
        deadline = time.time() + 20
        units_dir = os.path.join(self.root, "crash", "units")
        while time.time() < deadline:
            # count only finished (renamed) result files, not in-flight *.tmp writes
            if os.path.isdir(units_dir) and sum(
                    1 for f in os.listdir(units_dir) if not f.endswith(".tmp")) >= 5:
                break
            time.sleep(0.02)
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        done_before = set(Pipeline("crash", self.root).results())
        self.assertTrue(5 <= len(done_before) < 20)
        out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        self.assertIn("FINISHED", out.stdout)
        final = Pipeline("crash", self.root)
        self.assertEqual(len(final.results()), 20)
        with open(os.path.join(self.root, "executed.log")) as fh:
            executed = fh.read().split()
        for u in done_before:  # each unit finished before the kill ran exactly once
            self.assertEqual(executed.count(u), 1, u)
        for rec in os.listdir(units_dir):
            with open(os.path.join(units_dir, rec)) as fh:
                json.load(fh)  # every result file is intact JSON

    def test_sigterm_converts_to_clean_stop(self):
        script = textwrap.dedent(f"""
            import sys, time
            sys.path.insert(0, {ROOT!r})
            from freepipe import Pipeline
            from freepipe._util import install_signal_handlers, sleep
            install_signal_handlers()
            run = Pipeline("term", {self.root!r})
            try:
                run.map(["a", "b", "c"], lambda x: sleep(0.5) or x)
            except KeyboardInterrupt:
                print("STOPPED"); sys.exit(0)
        """)
        proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
        time.sleep(1.0)
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=10)
        self.assertIn("STOPPED", out)
        self.assertTrue(Pipeline("term", self.root).results())  # progress survived


if __name__ == "__main__":
    unittest.main()
