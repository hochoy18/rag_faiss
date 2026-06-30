"""app/embeddings.py 单元测试（需要 Ollama 运行 + 模型已 pull）。"""

from __future__ import annotations

import pytest

from app.embeddings import (
    EmbeddingModel,
    get_embedding_model,
    reset_embedding_model,
)

pytestmark = pytest.mark.requires_ollama


# ====== 属性 ======
class TestEmbeddingProperties:
    def test_dimension_is_positive_int(self, embedding_model: EmbeddingModel):
        assert isinstance(embedding_model.dimension, int)
        assert embedding_model.dimension > 0

    def test_dimension_matches_known_model(self, embedding_model: EmbeddingModel):
        # qwen3-embedding:0.6b 输出 1024 维
        assert embedding_model.dimension == 1024

    def test_model_name_matches_settings(self, embedding_model: EmbeddingModel):
        assert "qwen3" in embedding_model.model_name.lower()

    def test_base_url_is_http(self, embedding_model: EmbeddingModel):
        assert embedding_model.base_url.startswith("http")


# ====== embed ======
class TestEmbed:
    def test_embed_query_returns_vector(self, embedding_model: EmbeddingModel):
        vec = embedding_model.embed_query("什么是 RAG？")
        assert isinstance(vec, list)
        assert all(isinstance(x, float) for x in vec)
        assert len(vec) == embedding_model.dimension

    def test_embed_batch_returns_same_count(self, embedding_model: EmbeddingModel):
        texts = ["苹果", "香蕉", "FAISS", "RAG"]
        vecs = embedding_model.embed(texts)
        assert len(vecs) == 4
        for v in vecs:
            assert len(v) == embedding_model.dimension

    def test_embed_empty_list_returns_empty(self, embedding_model: EmbeddingModel):
        assert embedding_model.embed([]) == []

    def test_similar_texts_have_smaller_distance(self, embedding_model: EmbeddingModel):
        """'苹果是水果' 和 '香蕉是水果' 应比 '苹果是水果' 和 'iPhone 15' 更相近。"""
        import math

        v1 = embedding_model.embed_query("苹果是水果")
        v2 = embedding_model.embed_query("香蕉是水果")
        v3 = embedding_model.embed_query("iPhone 15 智能手机")

        def l2(a, b):
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

        d12 = l2(v1, v2)
        d13 = l2(v1, v3)
        assert d12 < d13, f"同主题应更近：d12={d12:.4f}, d13={d13:.4f}"


# ====== 工厂 ======
class TestEmbeddingFactory:
    def test_factory_singleton(self):
        reset_embedding_model()
        a = get_embedding_model()
        b = get_embedding_model()
        assert a is b

    def test_reset_clears_singleton(self):
        a = get_embedding_model()
        reset_embedding_model()
        b = get_embedding_model()
        assert a is not b


# ====== 错误处理 ======
class TestEmbeddingErrors:
    def test_bad_url_raises_with_hints(self, ollama_settings):
        bad = ollama_settings.model_copy(
            update={"ollama_base_url": "http://localhost:1"}
        )
        with pytest.raises(RuntimeError) as exc_info:
            EmbeddingModel(bad)
        msg = str(exc_info.value)
        # 错误信息应包含排查步骤
        assert "ollama serve" in msg
        assert "ollama pull" in msg
