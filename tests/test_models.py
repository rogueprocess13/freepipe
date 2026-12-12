import os
import tempfile
import unittest

from freepipe import Config, HealthTracker, ModelCatalog
from freepipe import ErrorClass as E
from freepipe.models import DEFAULT_PREFER, is_free
from freepipe.testing import MockServer


def model(mid, ctx=100000, params=("tools",), price="0"):
    return {"id": mid, "context_length": ctx, "supported_parameters": list(params),
            "pricing": {"prompt": price, "completion": price}, "top_provider": {"max_completion_tokens": 8000}}


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = [1000.0]
        self.h = HealthTracker(os.path.join(self.tmp.name, "h.json"), quarantine_after=3,
                               quarantine_secs=1800, gone_secs=86400, clock=lambda: self.now[0])

    def test_three_consecutive_hard_failures_quarantine_30min(self):
        for _ in range(2):
            self.h.record("m", E.SERVER)
        self.assertFalse(self.h.is_quarantined("m"))
        self.h.record("m", E.TIMEOUT)
        self.assertTrue(self.h.is_quarantined("m"))
        self.now[0] += 1801
        self.assertFalse(self.h.is_quarantined("m"))

    def test_success_resets_streak(self):
        self.h.record("m", E.SERVER)
        self.h.record("m", E.SERVER)
        self.h.record("m", None)
        self.h.record("m", E.SERVER)
        self.assertFalse(self.h.is_quarantined("m"))

    def test_not_model_fault_is_ignored(self):
        for _ in range(10):
            self.h.record("m", E.RATE_LIMIT)
            self.h.record("m", E.TRUNCATED)
            self.h.record("m", E.NETWORK)
        self.assertFalse(self.h.is_quarantined("m"))

    def test_model_gone_quarantines_at_once(self):
        self.h.record("m", E.MODEL_GONE)
        self.assertTrue(self.h.is_quarantined("m"))
        self.now[0] += 3600
        self.assertTrue(self.h.is_quarantined("m"))

    def test_score_decays_and_persists(self):
        self.h.record("m", E.SERVER)
        s1 = self.h.status()["m"]["score"]
        self.h.record("m", None)
        self.assertGreater(self.h.status()["m"]["score"], s1)
        self.assertLess(s1, 1.0)
        self.h.clear("m")
        self.assertNotIn("m", self.h.status())


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.srv = MockServer().__enter__()
        self.addCleanup(self.srv.__exit__, None, None, None)
        self.srv.models = [
            model(DEFAULT_PREFER[0], 1_000_000, ("tools", "reasoning")),
            model(DEFAULT_PREFER[1], 500_000, ("tools",)),
            model("other/big:free", 2_000_000, ("tools",)),
            model("other/notools:free", 3_000_000, ("reasoning",)),
            model("paid/model", 9_000_000, ("tools",), price="0.001"),
            model("openrouter/free", 9_000_000, ("tools",)),
        ]
        self.cfg = Config(api_key="k" * 12, base_url=self.srv.base_url, state_dir=self.tmp.name, models_ttl=3600)

    def test_is_free(self):
        self.assertTrue(is_free(model("a")))
        self.assertFalse(is_free(model("a", price="0.1")))

    def test_filters_free_and_orders_preferred_first(self):
        cat = ModelCatalog(self.cfg)
        ids = cat.candidates(["tools"])
        self.assertEqual(ids[:2], DEFAULT_PREFER[:2])
        self.assertIn("other/big:free", ids)
        self.assertNotIn("paid/model", ids)
        self.assertNotIn("openrouter/free", ids)       # router never auto-picked
        self.assertNotIn("other/notools:free", ids)    # lacks capability

    def test_pick_min_context_prefer_avoid(self):
        cat = ModelCatalog(self.cfg)
        self.assertEqual(cat.pick(["tools"]), DEFAULT_PREFER[0])
        self.assertEqual(cat.pick(["tools"], min_context=1_500_000), "other/big:free")
        self.assertEqual(cat.pick(["tools"], prefer=["other/big:free"]), "other/big:free")
        self.assertEqual(cat.pick(["tools"], avoid=[DEFAULT_PREFER[0]]), DEFAULT_PREFER[1])
        self.assertEqual(cat.pick(["reasoning"]), DEFAULT_PREFER[0])

    def test_retired_preferred_id_dropped(self):
        self.srv.models = [m for m in self.srv.models if m["id"] != DEFAULT_PREFER[0]]
        self.assertNotIn(DEFAULT_PREFER[0], ModelCatalog(self.cfg).candidates(["tools"]))

    def test_cache_ttl(self):
        cat = ModelCatalog(self.cfg)
        cat.list()
        self.srv.models = []
        self.assertTrue(cat.list())                 # served from cache
        self.assertEqual(cat.list(refresh=True), [])  # refresh sees the change

    def test_stale_cache_used_when_fetch_fails(self):
        cat = ModelCatalog(self.cfg)
        cat.list()
        cfg2 = Config(api_key="k" * 12, base_url="http://127.0.0.1:1/api/v1", state_dir=self.tmp.name, models_ttl=0)
        self.assertTrue(ModelCatalog(cfg2).list())

    def test_offline_fallback_to_preference_list(self):
        cfg = Config(api_key="k" * 12, base_url="http://127.0.0.1:1/api/v1", state_dir=self.tmp.name + "/new")
        self.assertEqual(ModelCatalog(cfg).candidates(["tools"]), DEFAULT_PREFER)

    def test_quarantined_excluded(self):
        cat = ModelCatalog(self.cfg)
        cat.health.record(DEFAULT_PREFER[0], E.MODEL_GONE)
        self.assertEqual(cat.pick(["tools"]), DEFAULT_PREFER[1])
        self.assertIn(DEFAULT_PREFER[0], cat.candidates(["tools"], include_quarantined=True))

    def test_client_records_gone_model_into_health(self):
        from freepipe import Client
        from freepipe import testing as T
        self.srv.queue(T.gone())
        cfg = Config(api_key="k" * 12, base_url=self.srv.base_url, state_dir=self.tmp.name,
                     rpm=6000, min_spacing=0, daily_keep=0)
        Client(cfg).chat([{"role": "user", "content": "x"}], "retired/model:free")
        self.assertTrue(HealthTracker.from_config(cfg).is_quarantined("retired/model:free"))


if __name__ == "__main__":
    unittest.main()
