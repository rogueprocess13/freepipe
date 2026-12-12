"""Shared test helpers (offline only)."""
import tempfile
import unittest

from freepipe import Client, Config, Ladder
from freepipe.testing import MockServer


class MockedTestCase(unittest.TestCase):
    """Starts a MockServer and a temp state dir per test; builds fast clients."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.srv = MockServer().__enter__()
        self.addCleanup(self.srv.__exit__, None, None, None)
        self.addCleanup(self._tmp.cleanup)

    def config(self, **kw) -> Config:
        base = dict(api_key="test-key-0123456789", base_url=self.srv.base_url, state_dir=self.tmp + "/state",
                    backoff=(0.0, 0.0, 0.0), jitter=0.0, rpm=6000, min_spacing=0.0, daily_keep=0,
                    timeout=5.0)
        base.update(kw)
        return Config(**base)

    def client(self, **kw) -> Client:
        return Client(self.config(**kw))

    def ladder(self, models=("mock/a:free", "mock/b:free"), sleeps=None, throttle=None, **kw) -> Ladder:
        cfg = self.config(**kw)
        record = sleeps if sleeps is not None else []
        return Ladder(Client(cfg, throttle=throttle), list(models), config=cfg, sleep=record.append)
