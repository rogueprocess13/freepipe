import multiprocessing as mp
import os
import tempfile
import time
import unittest

from freepipe import BudgetExhausted, DailyBudget, Throttle


def _worker(path, n, spacing, q):
    t = Throttle(path, rpm=1000, min_spacing=spacing)
    for _ in range(n):
        t.acquire()
        q.put(time.time())


class ThrottleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "throttle.json")

    def test_min_spacing(self):
        t = Throttle(self.path, rpm=1000, min_spacing=0.2)
        stamps = []
        for _ in range(4):
            t.acquire()
            stamps.append(time.time())
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        self.assertTrue(all(g >= 0.18 for g in gaps), gaps)

    def test_window_limit(self):
        t = Throttle(self.path, rpm=3, min_spacing=0, window=1.0)
        t0 = time.time()
        for _ in range(4):
            t.acquire()
        self.assertGreaterEqual(time.time() - t0, 0.95)  # 4th waits for the window to slide

    def test_shared_across_processes(self):
        ctx = mp.get_context("fork")
        q = ctx.Queue()
        procs = [ctx.Process(target=_worker, args=(self.path, 4, 0.15, q)) for _ in range(3)]
        for p in procs:
            p.start()
        stamps = sorted(q.get(timeout=30) for _ in range(12))
        for p in procs:
            p.join(10)
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        self.assertEqual(len(stamps), 12)
        self.assertTrue(all(g >= 0.12 for g in gaps), min(gaps))

    def test_penalize_blocks_and_wait_until_clear(self):
        t = Throttle(self.path, rpm=1000, min_spacing=0)
        t.penalize(0.4)
        self.assertGreater(t.next_free_in(), 0.2)
        waited = t.wait_until_clear()
        self.assertGreaterEqual(waited, 0.3)
        self.assertEqual(t.next_free_in(), 0.0)

    def test_acquire_timeout(self):
        t = Throttle(self.path, rpm=1000, min_spacing=0)
        t.penalize(30)
        with self.assertRaises(TimeoutError):
            t.acquire(timeout=0.2)

    def test_corrupt_state_file_recovers(self):
        with open(self.path, "w") as fh:
            fh.write("{not json")
        Throttle(self.path, rpm=1000, min_spacing=0).acquire()


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "budget.json")
        self.now = [1_800_000_000.0]

    def budget(self, **kw):
        return DailyBudget(self.path, clock=lambda: self.now[0], **kw)

    def test_reserve_and_hard_stop_at_margin(self):
        b = self.budget(limit=10, keep=3)
        for _ in range(7):
            b.reserve()
        self.assertEqual(b.remaining(), 3)
        with self.assertRaises(BudgetExhausted):
            b.reserve()
        b.refund()
        b.reserve()

    def test_reserve_n(self):
        b = self.budget(limit=10, keep=0)
        b.reserve(4)
        with self.assertRaises(BudgetExhausted):
            b.reserve(7)
        self.assertEqual(b.remaining(), 6)

    def test_resets_on_utc_day_change(self):
        b = self.budget(limit=5, keep=0)
        b.reserve(5)
        self.now[0] += 86400
        self.assertEqual(b.remaining(), 5)

    def test_sync_from_server(self):
        b = self.budget(limit=1000, keep=100)
        b.reserve(2)
        b.sync({"used": 880, "limit": 1000, "remaining": 120})
        self.assertEqual(b.remaining(), 120)
        b.reserve(10)
        self.assertEqual(b.remaining(), 110)
        with self.assertRaises(BudgetExhausted):
            b.reserve(11)  # would dip below the 100 reserve

    def test_sync_none_is_noop(self):
        b = self.budget(limit=10, keep=0)
        b.sync(None)
        self.assertEqual(b.remaining(), 10)

    def test_concurrent_reserve(self):
        ctx = mp.get_context("fork")
        b = self.budget(limit=1000, keep=0)

        def work(path):
            d = DailyBudget(path, 1000, 0, clock=lambda: 1_800_000_000.0)
            for _ in range(10):
                d.reserve()
        procs = [ctx.Process(target=work, args=(self.path,)) for _ in range(4)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(20)
        self.assertEqual(b.snapshot()["used_local"], 40)


if __name__ == "__main__":
    unittest.main()


class FakeTime:
    """A clock that only moves when somebody sleeps."""

    def __init__(self, t=1_000_000.0):
        self.t = t
        self.slept = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s
        self.slept += s


class HeadroomAndGraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "throttle.json")
        self.marker = os.path.join(self.tmp.name, "interactive.touch")
        self.ft = FakeTime()

    def throttle(self, **kw):
        return Throttle(self.path, clock=self.ft.now, sleep=self.ft.sleep, **kw)

    def touch(self, at):
        with open(self.marker, "a"):
            pass
        os.utime(self.marker, (at, at))

    def test_default_batch_rate_leaves_headroom_under_the_account_limit(self):
        """12 rpm batch: never more than 12 starts in any 60 s window and >= 5 s apart, so a 20 rpm
        account always has >= 8 requests/minute free for interactive agents (which bypass this throttle)."""
        t = self.throttle(rpm=12)
        starts = []
        for _ in range(150):
            t.acquire()
            starts.append(self.ft.now())
        gaps = [b - a for a, b in zip(starts, starts[1:])]
        self.assertGreaterEqual(min(gaps), 5.0 - 1e-6)
        worst = max(sum(1 for s in starts if w <= s < w + 60) for w in starts)
        self.assertLessEqual(worst, 12)
        self.assertGreaterEqual(20 - worst, 8)
        self.assertAlmostEqual((starts[-1] - starts[0]) / 149, 5.0, delta=0.01)   # 150 calls ~ 12.5 min

    def test_rpm_comes_from_the_environment(self):
        from freepipe import Config
        old = os.environ.get("FREEPIPE_RPM")
        os.environ["FREEPIPE_RPM"] = "8"
        try:
            cfg = Config.from_env()
            self.assertEqual((cfg.rpm, cfg.spacing), (8, 7.5))
            self.assertEqual(Throttle.from_config(cfg).rpm, 8)
        finally:
            if old is None:
                del os.environ["FREEPIPE_RPM"]
            else:
                os.environ["FREEPIPE_RPM"] = old

    def test_grace_holds_batch_back_while_marker_is_fresh(self):
        t = self.throttle(rpm=1000, min_spacing=0, grace_file=self.marker, grace_secs=30)
        self.touch(self.ft.now() - 10)                        # touched 10 s ago: 20 s of grace left
        waited = t.acquire()
        self.assertAlmostEqual(waited, 20.0, delta=0.1)
        self.assertAlmostEqual(t.acquire(), 0.0, delta=0.01)  # marker is stale now

    def test_grace_is_bounded_even_if_the_marker_keeps_moving(self):
        t = self.throttle(rpm=1000, min_spacing=0, grace_file=self.marker, grace_secs=30, grace_max=12)
        real_sleep = self.ft.sleep

        def chatty_sleep(s):
            real_sleep(s)
            self.touch(self.ft.now())                          # a new interactive request every sleep
        t._sleep = chatty_sleep
        self.touch(self.ft.now())
        waited = t.acquire()
        self.assertLessEqual(waited, 12 + 5.1)                 # grace_max plus one polling slice
        self.assertGreaterEqual(waited, 12)

    def test_grace_off_without_file_or_with_zero_seconds(self):
        self.touch(self.ft.now())
        self.assertEqual(self.throttle(rpm=1000, min_spacing=0).acquire(), 0.0)
        self.assertEqual(self.throttle(rpm=1000, min_spacing=0, grace_file=self.marker, grace_secs=0).acquire(), 0.0)
        self.assertEqual(self.throttle(rpm=1000, min_spacing=0, grace_file=os.path.join(self.tmp.name, "none"),
                                       grace_secs=30).acquire(), 0.0)

    def test_wait_until_clear_respects_grace_and_does_not_claim_a_slot(self):
        t = self.throttle(rpm=1000, min_spacing=0, grace_file=self.marker, grace_secs=30)
        self.touch(self.ft.now() - 5)
        self.assertAlmostEqual(t.wait_until_clear(), 25.0, delta=0.1)
        self.assertEqual(t._load()["stamps"], [])

    def test_mark_interactive_creates_and_refreshes_the_marker(self):
        from freepipe import mark_interactive
        p = os.path.join(self.tmp.name, "sub", "interactive.touch")
        mark_interactive(p)
        self.assertTrue(os.path.exists(p))
        os.utime(p, (1, 1))
        mark_interactive(p)
        self.assertGreater(os.stat(p).st_mtime, 1000)
        mark_interactive("/proc/definitely/not/writable/x")     # never raises

    def test_config_wires_grace_into_the_throttle(self):
        from freepipe import Config
        cfg = Config(state_dir=self.tmp.name, grace_secs=45)
        t = Throttle.from_config(cfg)
        self.assertEqual((t.grace_file, t.grace_secs, t.grace_max), (os.path.join(self.tmp.name, "interactive.touch"), 45.0, 300.0))
