import contextlib
import io
import os
import tempfile
import unittest

from freepipe import ErrorClass, cli
from freepipe import testing as T
from freepipe.adapters import openclaw
from freepipe.errors import FATAL, RETRYABLE, SWITCH_MODEL
from tests.helpers import MockedTestCase


class CliTests(MockedTestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        env = {"FREEPIPE_BASE_URL": self.srv.base_url, "FREEPIPE_STATE_DIR": self.tmp + "/cli",
               "FREEPIPE_RPM": "6000", "FREEPIPE_MIN_SPACING": "0", "FREEPIPE_BACKOFF": "0,0",
               "FREEPIPE_DAILY_KEEP": "0", "OPENROUTER_API_KEY": "cli-test-key-123456"}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(list(argv))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return code, out.getvalue(), err.getvalue()

    def test_selftest(self):
        code, out, _ = self.run_cli("selftest")
        self.assertEqual((code, out.strip()), (0, "selftest ok"))

    def test_status_never_prints_key(self):
        code, out, err = self.run_cli("status")
        self.assertEqual(code, 0)
        self.assertIn("990", out)
        self.assertNotIn("cli-test-key", out + err)

    def test_models(self):
        self.srv.models = [{"id": "x/y:free", "context_length": 1000, "supported_parameters": ["tools"],
                            "pricing": {"prompt": "0", "completion": "0"}, "top_provider": {}}]
        code, out, _ = self.run_cli("models")
        self.assertEqual(code, 0)
        self.assertIn("x/y:free", out)

    def test_call_json_and_text(self):
        self.srv.queue(T.ok('{"a": 1}'))
        code, out, _ = self.run_cli("call", "q", "--json", "--model", "m/a:free")
        self.assertEqual((code, out.strip()), (0, '{"a": 1}'))
        self.srv.queue(T.ok("hello"))
        code, out, _ = self.run_cli("call", "q", "--model", "m/a:free")
        self.assertEqual((code, out.strip()), (0, "hello"))

    def test_call_default_and_failure_exit_codes(self):
        self.srv.router = lambda b, n: T.server_error()
        code, out, _ = self.run_cli("call", "q", "--json", "--model", "m/a:free", "--default", '{"d": 1}')
        self.assertEqual((code, out.strip()), (3, '{"d": 1}'))
        code, _, err = self.run_cli("call", "q", "--model", "m/a:free")
        self.assertEqual(code, 2)
        self.assertIn("FAILED", err)

    def test_bench_respects_budget(self):
        self.srv.router = lambda b, n: T.ok('{"relevant": true, "topic": "x", "score": 3}')
        code, out, _ = self.run_cli("bench", "--models", "m/a:free,m/b:free", "--tasks", "cls",
                                    "--per-cell", "5", "--budget", "3")
        self.assertEqual(code, 0)
        self.assertEqual(len(self.srv.requests), 3)
        self.assertIn("requests sent: 3", out)


class AdapterAndEnumTests(unittest.TestCase):
    def test_run_command_job_outputs(self):
        def run(fn):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = openclaw.run_command_job(fn)
            return code, buf.getvalue()
        self.assertEqual(run(lambda: "done  ok\n 5 items"), (0, "done ok 5 items\n"))
        self.assertEqual(run(lambda: None), (0, "NO_REPLY\n"))
        self.assertEqual(run(lambda: "NO_REPLY"), (0, "NO_REPLY\n"))
        code, out = run(lambda: 1 / 0)
        self.assertEqual(code, 1)
        self.assertTrue(out.startswith("ERROR: ZeroDivisionError") and out.count("\n") == 1)

    def test_config_with_key_file_does_not_leak(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as fh:
            fh.write("super-secret-key-xyz\n")
        self.addCleanup(os.unlink, fh.name)
        cfg = openclaw.config_with_key_file(fh.name)
        self.assertEqual(cfg.resolve_key(), "super-secret-key-xyz")
        self.assertNotIn("super-secret", repr(cfg))

    def test_every_error_class_is_categorised(self):
        covered = RETRYABLE | FATAL | SWITCH_MODEL
        self.assertEqual(set(ErrorClass) - covered, set())
        self.assertEqual(len(ErrorClass), 14)

    def test_core_does_not_import_adapter(self):
        import subprocess, sys
        code = "import freepipe, sys; sys.exit(1 if 'freepipe.adapters.openclaw' in sys.modules else 0)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
