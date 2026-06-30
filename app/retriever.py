"""检索器：在 FaissStore 之上做一层薄封装，预留 rerank 钩子。"""

from __future__ import annotations

from langchain_core.documents import Document

from .config import Settings, get_settings
from .vectorstore import FaissStore


class Retriever:
    """
    检索器。

    当前实现 = FaissStore.search；v0.2 可在 _rerank 处插入 cross-encoder 等精排模型。
    """

    def __init__(
        self,
        store: FaissStore,
        settings: Settings | None = None,
    ) -> None:
        if not store.is_ready:
            raise ValueError("FaissStore 未就绪，请先 from_documents() 或 load()。")
        self._store = store
        self._default_k = (settings or get_settings()).top_k

    @property
    def store(self) -> FaissStore:
        return self._store

    def retrieve(
        self,
        query: str,
        k: int | None = None,
    ) -> list[tuple[Document, float]]:
        """
        检索 top-k（默认 settings.top_k）。

        Returns:
            list[(Document, score)]，score 为 L2 距离（越小越相似）。
        """
        n = k if k is not None else self._default_k
        hits = self._store.search(query, n)
        return self._rerank(query, hits)

    def _rerank(
        self,
        query: str,
        hits: list[tuple[Document, float]],
    ) -> list[tuple[Document, float]]:
        # TODO(v0.2): 接入 cross-encoder / bge-reranker 等精排模型
        return hits
