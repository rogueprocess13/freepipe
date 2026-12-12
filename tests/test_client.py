import json
import unittest

from freepipe import ErrorClass as E, FatalError
from freepipe.client import parse_retry_after
from freepipe.config import Config
from freepipe import testing as T
from tests.helpers import MockedTestCase

MSG = [{"role": "user", "content": "hi"}]


class ClassificationTests(MockedTestCase):
    def check(self, behaviour, expected, **kw):
        self.srv.queue(behaviour)
        res = self.client().chat(MSG, "mock/a:free", **kw)
        self.assertEqual(res.error, expected, res.error_message)
        return res

    def test_ok(self):
        self.srv.queue(T.ok("hello", reasoning_tokens=7))
        res = self.client().chat(MSG, "mock/a:free")
        self.assertTrue(res.ok)
        self.assertEqual((res.text, res.reasoning_tokens, res.prompt_tokens), ("hello", 7, 10))

    def test_rate_limit_with_and_without_retry_after(self):
        res = self.check(T.rate_limit(), E.RATE_LIMIT)
        self.assertIsNone(res.retry_after)
        res = self.check(T.rate_limit(retry_after=17), E.RATE_LIMIT)
        self.assertEqual(res.retry_after, 17.0)

    def test_upstream_429(self):
        res = self.check(T.upstream_429(), E.UPSTREAM_429)
        self.assertEqual(res.error_info["provider"], "ExampleProvider")

    def test_daily_limit_from_server(self):
        self.check(T.daily_limit(), E.DAILY_LIMIT)

    def test_status_codes(self):
        self.check(T.neg_balance(), E.NEGATIVE_BALANCE)
        self.check(T.unauthorized(), E.AUTH)
        self.check(T.gone(), E.MODEL_GONE)
        self.check(T.server_error(502), E.SERVER)
        self.check(T.server_error(503), E.SERVER)

    def test_body_level_failures(self):
        self.check(T.body_error(), E.BODY_ERROR)
        self.check(T.midstream_error(), E.BODY_ERROR)
        self.check(T.bad_json(), E.BAD_JSON)
        self.check(T.empty_stop(), E.EMPTY)
        self.check(T.text_tool_call(), E.TEXT_TOOL_CALL)

    def test_truncation(self):
        res = self.check(T.empty_length(), E.TRUNCATED)
        self.assertEqual(res.reasoning_tokens, 4000)
        res = self.check(T.truncated(), E.TRUNCATED)
        self.assertEqual(res.text, '{"a": ')

    def test_body_error_with_429_code_is_rate_limit(self):
        self.check({"status": 200, "body": {"error": {"code": 429, "message": "slow down"}}}, E.RATE_LIMIT)

    def test_timeout(self):
        self.srv.queue(T.slow(2.0))
        res = self.client().chat(MSG, "mock/a:free", timeout=0.5)
        self.assertEqual(res.error, E.TIMEOUT)
        self.assertLess(res.latency, 1.8)

    def test_network_error(self):
        cfg = self.config(base_url="http://127.0.0.1:1/api/v1")
        from freepipe import Client
        res = Client(cfg).chat(MSG, "mock/a:free")
        self.assertEqual(res.error, E.NETWORK)

    def test_tool_calls_normalised(self):
        tc = [{"id": "c1", "type": "function", "function": {"name": "exec", "arguments": '{"command": "ls"}'}}]
        self.srv.queue(T.ok("", tool_calls=tc, finish="tool_calls"))
        res = self.client().chat(MSG, "mock/a:free", tools=[{"type": "function", "function": {"name": "exec"}}])
        self.assertTrue(res.ok)
        self.assertEqual(res.tool_calls[0]["args"], {"command": "ls"})

    def test_request_body_options(self):
        self.srv.queue(T.ok())
        self.client().chat(MSG, "mock/a:free", max_tokens=123, reasoning_effort="none", temperature=0.2,
                           response_format={"type": "json_object"})
        body = self.srv.requests[0]["body"]
        self.assertEqual((body["max_tokens"], body["reasoning"], body["temperature"]), (123, {"effort": "none"}, 0.2))
        self.assertNotIn("tools", body)
        self.assertEqual(body["_auth"], "present")
        self.srv.queue(T.ok())
        self.client().chat(MSG, "mock/a:free", reasoning_effort=None)
        self.assertNotIn("reasoning", self.srv.requests[1]["body"])

    def test_secret_never_in_error_message(self):
        key = "sk-or-v1-SECRETSECRETSECRET"
        self.srv.queue({"status": 500, "body": {"error": {"message": f"bad key {key} Bearer {key}"}}})
        res = self.client(api_key=key).chat(MSG, "mock/a:free")
        self.assertNotIn("SECRETSECRET", res.error_message)
        self.assertNotIn("SECRETSECRET", repr(self.config(api_key=key)))

    def test_retry_after_date_parse(self):
        self.assertEqual(parse_retry_after("12"), 12.0)
        self.assertIsNone(parse_retry_after(None))
        self.assertIsNone(parse_retry_after("garbage"))

    def test_missing_key(self):
        import os
        old = os.environ.pop("OPENROUTER_API_KEY", None)
        try:
            with self.assertRaises(FatalError):
                self.client(api_key=None).chat(MSG, "mock/a:free")
        finally:
            if old:
                os.environ["OPENROUTER_API_KEY"] = old

    def test_key_from_file_and_env(self):
        import os
        path = os.path.join(self.tmp, "key")
        with open(path, "w") as fh:
            fh.write("file-key-123456\n")
        self.assertEqual(Config(key_file=path).resolve_key(), "file-key-123456")
        os.environ["OPENROUTER_API_KEY"] = "env-key-123456"
        try:
            self.assertEqual(Config().resolve_key(), "env-key-123456")
            self.assertEqual(Config(key_file=path).resolve_key(), "file-key-123456")
        finally:
            del os.environ["OPENROUTER_API_KEY"]

    def test_env_overrides(self):
        import os
        os.environ["FREEPIPE_RPM"] = "7"
        os.environ["FREEPIPE_BACKOFF"] = "1,2"
        try:
            cfg = Config.from_env()
            self.assertEqual((cfg.rpm, cfg.backoff), (7, (1.0, 2.0)))
        finally:
            del os.environ["FREEPIPE_RPM"], os.environ["FREEPIPE_BACKOFF"]

    def test_sync_budget_and_key_info(self):
        c = self.client(daily_keep=0)
        info = c.sync_budget()
        self.assertEqual(info["free_model_daily_requests"]["remaining"], 990)
        self.assertEqual(c.budget.remaining(), 990)

    def test_local_daily_limit_blocks_request(self):
        c = self.client(daily_limit=3, daily_keep=2)
        c.chat(MSG, "mock/a:free")  # 3 -> 2 left, keep 2: allowed since left-1 >= keep
        res = c.chat(MSG, "mock/a:free")
        self.assertEqual(res.error, E.DAILY_LIMIT)
        self.assertEqual(len(self.srv.requests), 1)

    def test_budget_refunded_for_uncounted_failures(self):
        c = self.client(daily_limit=100, daily_keep=0)
        self.srv.queue(T.upstream_429(), T.rate_limit(), T.ok("fine"))
        for _ in range(3):
            c.chat(MSG, "mock/a:free")
        self.assertEqual(c.budget.snapshot()["used_local"], 1)


if __name__ == "__main__":
    unittest.main()
