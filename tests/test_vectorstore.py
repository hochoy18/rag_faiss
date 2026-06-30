"""app/vectorstore.py 单元测试（需要 Ollama）。"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.embeddings import EmbeddingModel
from app.vectorstore import FaissStore

pytestmark = pytest.mark.requires_ollama


@pytest.fixture
def sample_docs() -> list[Document]:
    return [
        Document(
            page_content="FAISS 是 Facebook AI 开发的向量相似度检索库。",
            metadata={"source": "/abs/ml.txt", "topic": "ml"},
        ),
        Document(
            page_content="RAG 检索增强生成结合了检索系统和 LLM。",
            metadata={"source": "/abs/rag.txt", "topic": "rag"},
        ),
        Document(
            page_content="苹果是一种常见的水果，富含维生素 C。",
            metadata={"source": "/abs/fruit.txt", "topic": "fruit"},
        ),
        Document(
            page_content="香蕉是热带水果，富含钾元素。",
            metadata={"source": "/abs/fruit.txt", "topic": "fruit"},
        ),
    ]


# ====== 构建 ======
class TestBuildIndex:
    def test_from_documents_builds_index(
        self, sample_docs, embedding_model: EmbeddingModel
    ):
        store = FaissStore.from_documents(sample_docs, embedding_model)
        assert store.size == len(sample_docs)
        assert store.is_ready

    def test_empty_docs_raises(self, embedding_model: EmbeddingModel):
        with pytest.raises(ValueError, match="docs 不能为空"):
            FaissStore.from_documents([], embedding_model)


# ====== 检索 ======
class TestSearch:
    def test_search_returns_top_k(self, sample_docs, embedding_model: EmbeddingModel):
        store = FaissStore.from_documents(sample_docs, embedding_model)
        hits = store.search("什么是 FAISS？", k=2)
        assert len(hits) == 2
        doc, score = hits[0]
        assert isinstance(doc, Document)
        assert isinstance(score, float)
        # top-1 应该是 FAISS 相关
        assert "FAISS" in doc.page_content

    def test_search_scores_are_strictly_ordered(
        self, sample_docs, embedding_model: EmbeddingModel
    ):
        store = FaissStore.from_documents(sample_docs, embedding_model)
        hits = store.search("水果", k=4)
        scores = [s for _, s in hits]
        assert scores == sorted(scores), "L2 距离应递增"

    def test_invalid_k_raises(
        self, sample_docs, embedding_model: EmbeddingModel
    ):
        store = FaissStore.from_documents(sample_docs, embedding_model)
        with pytest.raises(ValueError, match="k 必须"):
            store.search("x", k=0)


# ====== 保存 / 加载 ======
class TestPersistence:
    def test_save_creates_files(
        self, sample_docs, embedding_model: EmbeddingModel, tmp_storage
    ):
        store = FaissStore.from_documents(sample_docs, embedding_model)
        store.save(tmp_storage)
        assert (tmp_storage / "index.faiss").exists()
        assert (tmp_storage / "index.pkl").exists()

    def test_save_load_round_trip(
        self, sample_docs, embedding_model: EmbeddingModel, tmp_storage
    ):
        store = FaissStore.from_documents(sample_docs, embedding_model)
        store.save(tmp_storage)

        loaded = FaissStore.load(tmp_storage, embedding_model)
        assert loaded.size == store.size
        assert loaded.dimension == store.dimension

        # 检索结果应一致
        orig_hits = store.search("FAISS", k=2)
        loaded_hits = loaded.search("FAISS", k=2)
        assert [d.page_content for d, _ in orig_hits] == [
            d.page_content for d, _ in loaded_hits
        ]

    def test_load_missing_path_raises(
        self, embedding_model: EmbeddingModel, tmp_path
    ):
        with pytest.raises(FileNotFoundError, match="索引路径不存在"):
            FaissStore.load(tmp_path / "never_exists", embedding_model)

    def test_load_empty_dir_raises(
        self, embedding_model: EmbeddingModel, tmp_path
    ):
        """目录存在但缺 index.faiss / index.pkl，应给清晰错误提示。"""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="缺少必要文件"):
            FaissStore.load(empty_dir, embedding_model)


# ====== 守卫 ======
class TestGuards:
    def test_empty_store_size_zero(self, embedding_model: EmbeddingModel):
        store = FaissStore(embedding_model)
        assert store.size == 0
        assert not store.is_ready

    def test_empty_store_search_raises(self, embedding_model: EmbeddingModel):
        store = FaissStore(embedding_model)
        with pytest.raises(RuntimeError, match="索引未构建"):
            store.search("x")

    def test_empty_store_save_raises(
        self, embedding_model: EmbeddingModel, tmp_storage
    ):
        store = FaissStore(embedding_model)
        with pytest.raises(RuntimeError, match="索引为空"):
            store.save(tmp_storage)

    def test_dimension_property(
        self, sample_docs, embedding_model: EmbeddingModel
    ):
        store = FaissStore.from_documents(sample_docs, embedding_model)
        assert store.dimension == embedding_model.dimension
