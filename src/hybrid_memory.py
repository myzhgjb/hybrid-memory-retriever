"""Hybrid Memory Retriever - 面向 Agent 的零依赖混合长期记忆检索器.

灵感来源:
    - MemTensor/MemOS  (https://github.com/MemTensor/MemOS) 自演化记忆操作系统
    - memvid/memvid    (https://github.com/memvid/memvid)  单文件记忆层
    - aiming-lab/SimpleMem (https://github.com/aiming-lab/SimpleMem) 终身记忆

设计取舍:
    记忆检索不是单一的相关性打分, 而是多路信号的融合. 本实现把
    BM25 字面相关性 / 时间衰减 / 重要性权重 / 访问频率  four signals
    各自独立排序, 再用 RRF (Reciprocal Rank Fusion) 融合, 最后按 token
    预算裁剪出可直接塞进 prompt 的上下文. 纯标准库, 可离线运行.

本文件既是库也是可运行 demo:  python src/hybrid_memory.py
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 分词: 中文按单字切分, 英文/数字按词切分. 历史踩坑: 只用 [a-z0-9]+ 会漏中文,
# 必须显式加上中文范围, 否则中文记忆完全无法被检索到.
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")

STOPWORDS = {
    "the", "a", "an", "of", "is", "in", "to", "and", "for", "on", "with",
    "的", "了", "和", "是", "在", "我", "你", "它", "一个", "这", "那",
}


def tokenize(text: str) -> List[str]:
    """把文本切成小写 token, 过滤停用词和纯空白."""
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t and t not in STOPWORDS]


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数: 中文每字约 1 token, 英文每 4 字符约 1 token."""
    cjk = len(TOKEN_RE.findall(text))  # 以匹配到的单元数近似
    return max(1, cjk)


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------
@dataclass
class MemoryItem:
    """一条长期记忆.

    importance: 0.0~1.0, 人工或上游 agent 标注的重要程度.
    created_at: Unix 秒; 用于时间衰减.
    access_count / last_access: 使用痕迹, 驱动频率信号.
    """

    id: str
    content: str
    tags: List[str] = field(default_factory=list)
    importance: float = 0.5
    created_at: float = field(default_factory=time.time)
    access_count: int = 0
    last_access: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.importance = max(0.0, min(1.0, float(self.importance)))
        self.tags = list(self.tags)

    def touch(self) -> None:
        self.access_count += 1
        self.last_access = time.time()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "tags": self.tags,
            "importance": self.importance,
            "created_at": self.created_at,
            "access_count": self.access_count,
            "last_access": self.last_access,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryItem":
        return cls(
            id=data["id"],
            content=data["content"],
            tags=data.get("tags", []),
            importance=data.get("importance", 0.5),
            created_at=data.get("created_at", time.time()),
            access_count=data.get("access_count", 0),
            last_access=data.get("last_access", time.time()),
        )


@dataclass
class ScoredMemory:
    """检索结果: 记忆条目 + 融合分数 + 各分路原始名次."""

    item: MemoryItem
    score: float
    ranks: Dict[str, int] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - 仅展示用
        return f"ScoredMemory({self.item.id}, score={self.score:.4f})"


# ---------------------------------------------------------------------------
# 记忆仓库
# ---------------------------------------------------------------------------
class MemoryStore:
    """内存中的记忆仓库, 提供增删改查与持久化."""

    def __init__(self) -> None:
        self._items: Dict[str, MemoryItem] = {}

    def add(self, item: MemoryItem) -> None:
        if item.id in self._items:
            raise ValueError(f"duplicate memory id: {item.id}")
        self._items[item.id] = item

    def add_many(self, items: Iterable[MemoryItem]) -> None:
        for item in items:
            self.add(item)

    def get(self, item_id: str) -> Optional[MemoryItem]:
        return self._items.get(item_id)

    def remove(self, item_id: str) -> bool:
        return self._items.pop(item_id, None) is not None

    def all_items(self) -> List[MemoryItem]:
        return list(self._items.values())

    def update_importance(self, item_id: str, value: float) -> None:
        item = self._items.get(item_id)
        if item is None:
            raise KeyError(item_id)
        item.importance = max(0.0, min(1.0, value))

    def stats(self) -> dict:
        items = self.all_items()
        if not items:
            return {"count": 0, "avg_importance": 0.0, "total_access": 0}
        return {
            "count": len(items),
            "avg_importance": round(
                sum(i.importance for i in items) / len(items), 4
            ),
            "total_access": sum(i.access_count for i in items),
        }

    def to_json(self) -> str:
        return json.dumps(
            [i.to_dict() for i in self.all_items()], ensure_ascii=False, indent=2
        )

    def load_json(self, payload: str) -> int:
        data = json.loads(payload)
        loaded = 0
        for entry in data:
            item = MemoryItem.from_dict(entry)
            if item.id not in self._items:
                self._items[item.id] = item
                loaded += 1
        return loaded


# ---------------------------------------------------------------------------
# 单路打分器: 每一路独立产出一个排序, 供 RRF 融合
# ---------------------------------------------------------------------------
class BM25Index:
    """Okapi BM25 字面相关性索引, 支持中文单字 token."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_tokens: Dict[str, List[str]] = {}
        self._doc_len: Dict[str, int] = {}
        self._avg_len = 0.0
        self._df: Counter = Counter()
        self._n = 0

    def fit(self, items: Sequence[MemoryItem]) -> "BM25Index":
        self._doc_tokens.clear()
        self._doc_len.clear()
        self._df.clear()
        for item in items:
            toks = tokenize(item.content + " " + " ".join(item.tags))
            self._doc_tokens[item.id] = toks
            self._doc_len[item.id] = len(toks)
            for term in set(toks):
                self._df[term] += 1
        self._n = len(items)
        self._avg_len = (
            sum(self._doc_len.values()) / self._n if self._n else 0.0
        )
        return self

    def _idf(self, term: str) -> float:
        # +1 平滑, 避免 df=0 或接近 N 时 IDF 为负
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def score(self, query: str) -> Dict[str, float]:
        q_terms = tokenize(query)
        scores: Dict[str, float] = defaultdict(float)
        for item_id, toks in self._doc_tokens.items():
            tf = Counter(toks)
            dl = self._doc_len[item_id] or 1
            norm = 1 - self.b + self.b * (dl / (self._avg_len or 1))
            for term in q_terms:
                if term not in tf:
                    continue
                freq = tf[term]
                denom = freq + self.k1 * norm
                scores[item_id] += self._idf(term) * (freq * (self.k1 + 1)) / denom
        return dict(scores)


class RecencyScorer:
    """时间衰减: 刚写入的记忆分数更高, 半衰期可配置(单位:天)."""

    def __init__(self, half_life_days: float = 30.0, now: Optional[float] = None) -> None:
        self.half_life = half_life_days * 86400.0
        self.now = now if now is not None else time.time()

    def score(self, items: Sequence[MemoryItem]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for item in items:
            age = max(0.0, self.now - item.created_at)
            out[item.id] = math.pow(0.5, age / (self.half_life or 1.0))
        return out


class ImportanceScorer:
    """重要性打分: 直接使用条目自带的 importance 标注."""

    def score(self, items: Sequence[MemoryItem]) -> Dict[str, float]:
        return {i.id: i.importance for i in items}


class FrequencyScorer:
    """访问频率: log 归一化的访问次数, 频繁被用到的记忆优先."""

    def score(self, items: Sequence[MemoryItem]) -> Dict[str, float]:
        return {i.id: math.log1p(i.access_count) / math.log1p(100) for i in items}


# ---------------------------------------------------------------------------
# RRF 融合
# ---------------------------------------------------------------------------
def ranks_from_scores(scores: Dict[str, float]) -> List[str]:
    """把分数字典降序排成 id 列表, 同分按 id 稳定排序."""
    return sorted(scores, key=lambda k: (-scores[k], k))


def reciprocal_rank_fusion(
    rankings: Dict[str, Sequence[str]], k: int = 60
) -> Dict[str, float]:
    """多路名次融合: score(d) = sum(1 / (k + rank(d))).

    RRF 的优点是不需要各路分数归一化, 对量纲不敏感.
    """
    fused: Dict[str, float] = defaultdict(float)
    for ranking in rankings.values():
        for rank, item_id in enumerate(ranking, start=1):
            fused[item_id] += 1.0 / (k + rank)
    return dict(fused)


# ---------------------------------------------------------------------------
# 混合检索器
# ---------------------------------------------------------------------------
class HybridRetriever:
    """组合四路信号, 用 RRF 融合并按 token 预算裁剪出上下文."""

    def __init__(self, store: MemoryStore, rrf_k: int = 60) -> None:
        self.store = store
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        token_budget: int = 200,
        weights: Optional[Dict[str, float]] = None,
    ) -> List[ScoredMemory]:
        """返回融合排序后的 Top-N 记忆.

        weights: 各路在 RRF 中的重复次数(整数权重近似), 例如
                 {"bm25": 3, "recency": 1} 表示字面相关性贡献更大.
        """
        items = self.store.all_items()
        if not items:
            return []
        weights = weights or {"bm25": 1, "recency": 1, "importance": 1, "frequency": 1}

        index = BM25Index().fit(items)
        bm25_scores = index.score(query)
        recency_scores = RecencyScorer().score(items)
        importance_scores = ImportanceScorer().score(items)
        frequency_scores = FrequencyScorer().score(items)

        score_maps = {
            "bm25": bm25_scores,
            "recency": recency_scores,
            "importance": importance_scores,
            "frequency": frequency_scores,
        }

        # 每个权重用整数重复该排序, 实现加权 RRF
        rankings: Dict[str, Sequence[str]] = {}
        for name, score_map in score_maps.items():
            ranking = ranks_from_scores(score_map)
            repeat = max(0, int(weights.get(name, 1)))
            for rep in range(repeat):
                rankings[f"{name}#{rep}"] = ranking

        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)

        # BM25 为 0 的条目在纯字面 query 下不应入选
        results: List[ScoredMemory] = []
        for item_id, score in sorted(fused.items(), key=lambda kv: -kv[1]):
            if bm25_scores.get(item_id, 0.0) <= 0.0:
                continue
            item = self.store.get(item_id)
            if item is None:
                continue
            results.append(
                ScoredMemory(
                    item=item,
                    score=round(score, 6),
                    ranks={
                        name: (ranking.index(item_id) + 1 if item_id in ranking else -1)
                        for name, ranking in (
                            (n, ranks_from_scores(score_maps[n]))
                            for n in ("bm25", "recency", "importance", "frequency")
                        )
                    },
                )
            )

        results = results[:top_k]
        return self._apply_budget(results, token_budget)

    @staticmethod
    def _apply_budget(results: List[ScoredMemory], budget: int) -> List[ScoredMemory]:
        """按 token 预算裁剪, 超预算的条目丢弃(保持高分优先)."""
        kept: List[ScoredMemory] = []
        used = 0
        for result in results:
            cost = estimate_tokens(result.item.content)
            if used + cost > budget:
                continue
            result.item.touch()
            kept.append(result)
            used += cost
        return kept

    def build_context(
        self, query: str, top_k: int = 5, token_budget: int = 200
    ) -> str:
        """把检索结果拼成可直接放入 system prompt 的上下文文本."""
        results = self.retrieve(query, top_k=top_k, token_budget=token_budget)
        if not results:
            return "(无相关记忆)"
        lines = ["[长期记忆]"]
        for idx, result in enumerate(results, start=1):
            tags = ",".join(result.item.tags) if result.item.tags else "-"
            lines.append(f"{idx}. [{tags}] {result.item.content}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def build_demo_store() -> MemoryStore:
    store = MemoryStore()
    now = time.time()
    seeds = [
        ("m1", "用户偏好用中文交流, 说话直接高效, 不喜欢客套话。", ["user", "pref"], 0.9, 1),
        ("m2", "项目采用纯 Python 标准库, 零第三方依赖, 便于离线部署。", ["project", "tech"], 0.7, 5),
        ("m3", "上次讨论决定用 RRF 融合多路检索, 避免分数归一化。", ["decision"], 0.8, 2),
        ("m4", "用户所在城市是苏州, 目前是在校大学生。", ["user", "profile"], 0.6, 0),
        ("m5", "截图渲染必须用微软雅黑字体, 否则中文显示为方块。", ["project", "pitfall"], 0.85, 3),
        ("m6", "GitHub 建仓有窗口式限流, 需要串行加长退避。", ["ops", "pitfall"], 0.75, 1),
    ]
    for mid, content, tags, imp, access in seeds:
        store.add(
            MemoryItem(
                id=mid,
                content=content,
                tags=tags,
                importance=imp,
                created_at=now - 86400 * (int(mid[1]) * 3),
                access_count=access,
            )
        )
    return store


def demo() -> None:
    store = build_demo_store()
    retriever = HybridRetriever(store)
    print("=" * 60)
    print("Hybrid Memory Retriever Demo")
    print("=" * 60)
    print("仓库统计:", store.stats())
    for query in ["中文 交流 偏好", "截图 字体 中文", "GitHub 限流"]:
        print("\n>>> 查询:", query)
        results = retriever.retrieve(query, top_k=3, token_budget=120)
        for r in results:
            print(f"  - {r.item.id} score={r.score:.4f} bm25#{r.ranks['bm25']} :: {r.item.content}")
    print("\n>>> 拼装的上下文(prompt 就绪):")
    print(retriever.build_context("截图 字体 中文", top_k=3, token_budget=120))
    print("\n>>> JSON 持久化往返:")
    blob = store.to_json()
    fresh = MemoryStore()
    print("  载入条目数:", fresh.load_json(blob))


if __name__ == "__main__":
    demo()
