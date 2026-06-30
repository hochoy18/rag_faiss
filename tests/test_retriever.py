"""app/retriever.py 单元测试（需要 Ollama）。"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.embeddings import EmbeddingModel
from app.retriever import Retriever
from app.vectorstore import FaissStore

pytestmark = pytest.mark.requires_ollama


@pytest.fixture
def built_store(embedding_model: EmbeddingModel) -> FaissStore:
    docs = [
        Document(page_content="FAISS 是向量检索库。", metadata={"source": "/a/ml.txt"}),
        Document(page_content="RAG 结合检索和生成。", metadata={"source": "/a/rag.txt"}),
        Document(page_content="苹果是水果。", metadata={"source": "/a/fruit.txt"}),
        Document(page_content="香蕉含钾。", metadata={"source": "/a/fruit.txt"}),
    ]
    return FaissStore.from_documents(docs, embedding_model)


# ====== 基础检索 ======
class TestRetrieve:
    def test_default_k_uses_settings(
        self, built_store: FaissStore, test_settings
    ):
        r = Retriever(built_store, test_settings)
        hits = r.retrieve("FAISS 是什么？")
        # test_settings 用默认 top_k=4
        assert len(hits) == 4

    def test_explicit_k_overrides_default(
        self, built_store: FaissStore, test_settings
    ):
        r = Retriever(built_store, test_settings)
        hits = r.retrieve("水果", k=2)
        assert len(hits) == 2

    def test_returns_doc_and_score(
        self, built_store: FaissStore, test_settings
    ):
        r = Retriever(built_store, test_settings)
        hits = r.retrieve("FAISS", k=1)
        doc, score = hits[0]
        assert isinstance(doc, Document)
        assert isinstance(score, float)
        assert "FAISS" in doc.page_content


# ====== rerank 钩子 ======
class TestRerankHook:
    def test_rerank_is_noop(
        self, built_store: FaissStore, test_settings
    ):
        r = Retriever(built_store, test_settings)
        hits = r.retrieve("FAISS", k=2)
        reranked = r._rerank("FAISS", hits)
        # v0.1 钩子不动
        assert reranked == hits


# ====== 守卫 ======
class TestGuards:
    def test_unready_store_raises(self, embedding_model: EmbeddingModel):
        empty = FaissStore(embedding_model)
        with pytest.raises(ValueError, match="FaissStore 未就绪"):
            Retriever(empty)

    def test_store_property_exposes_underlying(
        self, built_store: FaissStore, test_settings
    ):
        r = Retriever(built_store, test_settings)
        assert r.store is built_store
