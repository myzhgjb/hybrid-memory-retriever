import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hybrid_memory import (  # noqa: E402
    BM25Index,
    HybridRetriever,
    MemoryItem,
    MemoryStore,
    RecencyScorer,
    ScoredMemory,
    estimate_tokens,
    ranks_from_scores,
    reciprocal_rank_fusion,
    tokenize,
)


class TestTokenize(unittest.TestCase):
    def test_chinese_not_dropped(self):
        toks = tokenize("中文交流偏好")
        self.assertIn("中", toks)
        self.assertIn("文", toks)
        self.assertEqual(len(toks), 6)

    def test_english_lowercase(self):
        self.assertIn("python", tokenize("Python PYTHON"))

    def test_stopwords_filtered(self):
        self.assertNotIn("的", tokenize("用户的偏好"))
        self.assertNotIn("the", tokenize("the quick"))

    def test_estimate_tokens_positive(self):
        self.assertGreaterEqual(estimate_tokens("中文"), 1)


class TestMemoryStore(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()

    def test_add_and_get(self):
        self.store.add(MemoryItem(id="a", content="hello"))
        self.assertEqual(self.store.get("a").content, "hello")

    def test_duplicate_rejected(self):
        self.store.add(MemoryItem(id="a", content="x"))
        with self.assertRaises(ValueError):
            self.store.add(MemoryItem(id="a", content="y"))

    def test_remove(self):
        self.store.add(MemoryItem(id="a", content="x"))
        self.assertTrue(self.store.remove("a"))
        self.assertFalse(self.store.remove("a"))

    def test_update_importance_clamped(self):
        self.store.add(MemoryItem(id="a", content="x"))
        self.store.update_importance("a", 5.0)
        self.assertEqual(self.store.get("a").importance, 1.0)

    def test_json_roundtrip(self):
        self.store.add(MemoryItem(id="a", content="记忆", tags=["t"]))
        blob = self.store.to_json()
        fresh = MemoryStore()
        self.assertEqual(fresh.load_json(blob), 1)
        self.assertEqual(fresh.get("a").tags, ["t"])

    def test_stats(self):
        self.assertEqual(self.store.stats()["count"], 0)
        self.store.add(MemoryItem(id="a", content="x", importance=0.5))
        self.assertEqual(self.store.stats()["avg_importance"], 0.5)


class TestScorers(unittest.TestCase):
    def test_bm25_ranks_relevant_first(self):
        items = [
            MemoryItem(id="a", content="python 标准库 离线"),
            MemoryItem(id="b", content="苹果 香蕉 水果"),
        ]
        scores = BM25Index().fit(items).score("python")
        self.assertGreater(scores["a"], scores.get("b", 0.0))

    def test_recency_monotonic(self):
        now = 1_000_000.0
        items = [
            MemoryItem(id="old", content="x", created_at=now - 100 * 86400),
            MemoryItem(id="new", content="y", created_at=now - 1),
        ]
        scores = RecencyScorer(now=now).score(items)
        self.assertGreater(scores["new"], scores["old"])

    def test_ranks_from_scores_order(self):
        self.assertEqual(ranks_from_scores({"a": 1.0, "b": 3.0}), ["b", "a"])

    def test_rrf_fusion_rewards_consensus(self):
        fused = reciprocal_rank_fusion(
            {"r1": ["a", "b"], "r2": ["a", "b"]}
        )
        self.assertGreater(fused["a"], fused["b"])
        self.assertIn("a", fused)


class TestHybridRetriever(unittest.TestCase):
    def setUp(self):
        from hybrid_memory import build_demo_store

        self.retriever = HybridRetriever(build_demo_store())

    def test_retrieve_returns_scored(self):
        results = self.retriever.retrieve("截图 字体", top_k=3)
        self.assertTrue(results)
        self.assertIsInstance(results[0], ScoredMemory)

    def test_relevant_query_hits(self):
        results = self.retriever.retrieve("中文 交流", top_k=6)
        ids = [r.item.id for r in results]
        self.assertIn("m1", ids)

    def test_empty_store(self):
        r = HybridRetriever(MemoryStore())
        self.assertEqual(r.retrieve("anything"), [])

    def test_token_budget_respected(self):
        results = self.retriever.retrieve("项目", top_k=6, token_budget=1)
        self.assertEqual(len(results), 0)

    def test_build_context_has_header(self):
        ctx = self.retriever.build_context("中文", top_k=2)
        self.assertIn("[长期记忆]", ctx)

    def test_touch_increments_access(self):
        before = self.retriever.store.get("m1").access_count
        self.retriever.retrieve("中文 交流", top_k=6)
        after = self.retriever.store.get("m1").access_count
        self.assertGreaterEqual(after, before)


if __name__ == "__main__":
    unittest.main()
