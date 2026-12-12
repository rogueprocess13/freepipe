import unittest

from freepipe import BudgetExhausted, DeadlineExceeded, ErrorClass as E, FatalError, StepFailed
from freepipe import testing as T
from tests.helpers import MockedTestCase

GOOD = '{"score": 3}'
SCHEMA = {"type": "object", "required": ["score"], "properties": {"score": {"type": "integer"}}}


class LadderTests(MockedTestCase):
    def run_json(self, ladder, **kw):
        return ladder.call_json("classify", schema=SCHEMA, **kw)

    def test_first_try(self):
        self.srv.queue(T.ok(GOOD))
        res = self.run_json(self.ladder())
        self.assertEqual((res.value, res.ok, len(res.attempts)), ({"score": 3}, True, 1))

    def test_retry_same_model_with_backoff_sequence(self):
        sleeps = []
        self.srv.queue(T.server_error(), T.server_error(), T.ok(GOOD))
        res = self.run_json(self.ladder(sleeps=sleeps, backoff=(20, 60, 180)))
        self.assertTrue(res.ok)
        self.assertEqual(sleeps, [20.0, 60.0])
        self.assertEqual({a.model for a in res.attempts}, {"mock/a:free"})

    def test_retry_after_is_minimum_wait(self):
        sleeps = []
        self.srv.queue(T.rate_limit(retry_after=45), T.ok(GOOD))
        self.run_json(self.ladder(sleeps=sleeps, backoff=(20,), throttle=False))
        self.assertEqual(sleeps, [45.0])

    def test_validation_retry_gets_error_text_then_fallback(self):
        self.srv.queue(T.ok('{"nope": 1}'), T.ok('{"nope": 2}'), T.ok(GOOD))
        res = self.run_json(self.ladder())
        self.assertEqual(res.model, "mock/b:free")
        second = self.srv.requests[1]["body"]["messages"][-1]["content"]
        self.assertIn("rejected", second)
        self.assertIn("missing required property 'score'", second)
        self.assertEqual([a.error_class for a in res.attempts], ["validation", "validation", None])
        self.assertEqual(len(self.srv.requests), 3)  # exactly one validation retry per model

    def test_validator_callable(self):
        def check(v):
            if v["score"] > 3:
                raise ValueError("score too high")
        self.srv.queue(T.ok('{"score": 5}'), T.ok(GOOD))
        res = self.run_json(self.ladder(), validator=check)
        self.assertEqual(res.value["score"], 3)
        self.assertIn("score too high", self.srv.requests[1]["body"]["messages"][-1]["content"])

    def test_model_gone_switches_immediately(self):
        sleeps = []
        self.srv.queue(T.gone(), T.ok(GOOD))
        res = self.run_json(self.ladder(sleeps=sleeps))
        self.assertEqual((res.model, sleeps), ("mock/b:free", []))

    def test_truncation_bumps_tokens_and_sets_effort_none(self):
        self.srv.queue(T.empty_length(), T.empty_length(), T.ok(GOOD))
        res = self.run_json(self.ladder(max_tokens=1000, max_tokens_cap=3000), max_tokens=1000)
        bodies = [r["body"] for r in self.srv.requests]
        self.assertEqual([b["max_tokens"] for b in bodies], [1000, 2000, 3000])
        self.assertEqual(bodies[0]["reasoning"], {"effort": "low"})
        self.assertEqual(bodies[1]["reasoning"], {"effort": "none"})
        self.assertTrue(res.ok)

    def test_never_sends_tools(self):
        self.srv.queue(T.ok(GOOD))
        self.run_json(self.ladder())
        self.assertNotIn("tools", self.srv.requests[0]["body"])
        self.assertNotIn("tool_choice", self.srv.requests[0]["body"])

    def test_text_tool_call_and_bad_json_retry(self):
        self.srv.queue(T.text_tool_call(), T.bad_json(), T.ok(GOOD))
        res = self.run_json(self.ladder())
        self.assertEqual([a.error_class for a in res.attempts], ["text_tool_call", "bad_json", None])

    def test_default_after_exhaustion(self):
        self.srv.router = lambda body, n: T.server_error()
        res = self.run_json(self.ladder(max_attempts=20), default={"score": 0})
        self.assertTrue(res.used_default)
        self.assertEqual(res.value, {"score": 0})
        self.assertEqual(len(res.attempts), 8)  # (1 + 3 retries) x 2 models

    def test_raises_step_failed_without_default(self):
        self.srv.router = lambda body, n: T.server_error()
        with self.assertRaises(StepFailed) as cm:
            self.run_json(self.ladder())
        self.assertEqual(len(cm.exception.attempts), 8)

    def test_attempt_cap(self):
        self.srv.router = lambda body, n: T.server_error()
        res = self.run_json(self.ladder(max_attempts=3), default=None)
        self.assertEqual(len(res.attempts), 3)

    def test_upstream_429_gives_one_retry_then_next_model(self):
        self.srv.queue(T.upstream_429(), T.upstream_429(), T.ok(GOOD))
        res = self.run_json(self.ladder())
        self.assertEqual([a.model for a in res.attempts], ["mock/a:free", "mock/a:free", "mock/b:free"])

    def test_fatal_errors_raise_even_with_default(self):
        for beh, exc in ((T.unauthorized(), FatalError), (T.neg_balance(), FatalError),
                         (T.daily_limit(), BudgetExhausted)):
            self.srv.queue(beh)
            with self.assertRaises(exc):
                self.run_json(self.ladder(), default={})

    def test_deadline(self):
        lad = self.ladder(backoff=(100,))
        lad.set_deadline(1000)
        lad._sleep = None  # use real sleep helper which checks the deadline
        lad.set_deadline(5)
        self.srv.queue(T.server_error(), T.ok(GOOD))
        with self.assertRaises(DeadlineExceeded):
            self.run_json(lad)

    def test_deadline_already_passed(self):
        lad = self.ladder()
        lad.deadline = 1.0
        with self.assertRaises(DeadlineExceeded):
            self.run_json(lad)

    def test_call_text_and_on_attempt(self):
        seen = []
        lad = self.ladder()
        lad.on_attempt = seen.append
        self.srv.queue(T.ok("  plain answer \n"))
        res = lad.call_text("q", step="s1")
        self.assertEqual(res.value, "plain answer")
        self.assertEqual((len(seen), seen[0].step), (1, "s1"))

    def test_quarantined_model_skipped(self):
        lad = self.ladder()
        for _ in range(3):
            lad.client.health.record("mock/a:free", E.SERVER)
        self.srv.queue(T.ok(GOOD))
        res = self.run_json(lad)
        self.assertEqual(res.model, "mock/b:free")


if __name__ == "__main__":
    unittest.main()
