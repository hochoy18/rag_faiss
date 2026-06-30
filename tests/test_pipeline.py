"""app/pipeline.py 端到端测试（需要 Ollama + LLM）。

用 data/ 现成文件做真实数据流测试。
"""

from __future__ import annotations

import pytest

from app.embeddings import EmbeddingModel
from app.loaders import load_documents
from app.pipeline import RAGPipeline
from app.splitters import split_documents

pytestmark = [pytest.mark.requires_ollama, pytest.mark.requires_llm, pytest.mark.slow]


# ====== 端到端：用 data/ 真实文件 ======
class TestPipelineE2E:
    def test_ingest_with_real_files(
        self, small_test_files, test_settings, embedding_model: EmbeddingModel
    ):
        """用 5 个真实公司文档做完整 ingest。"""
        pipeline = RAGPipeline(test_settings)
        # 复用已经 init 过的 embedding，避免重复探测维度
        pipeline._embedding = embedding_model  # type: ignore[attr-defined]

        data_dir = small_test_files[0].parent
        n = pipeline.ingest(data_dir, save=True)
        assert n > 0
        assert pipeline.is_ready
        assert pipeline.chunk_count == n

    def test_query_returns_answer_and_sources(
        self, small_test_files, test_settings, embedding_model: EmbeddingModel
    ):
        pipeline = RAGPipeline(test_settings)
        pipeline._embedding = embedding_model  # type: ignore[attr-defined]

        data_dir = small_test_files[0].parent
        pipeline.ingest(data_dir, save=False)

        result = pipeline.query("年假有几天？", k=3)
        assert "answer" in result
        assert "sources" in result
        assert len(result["sources"]) == 3
        # 答案应基于公司假期制度（top-1 应该是 docx）
        for s in result["sources"]:
            assert "content" in s
            assert "metadata" in s
            assert "score" in s
            assert isinstance(s["score"], float)
        # score 应递增
        scores = [s["score"] for s in result["sources"]]
        assert scores == sorted(scores)

    def test_query_stream_yields_content(
        self, small_test_files, test_settings, embedding_model: EmbeddingModel
    ):
        pipeline = RAGPipeline(test_settings)
        pipeline._embedding = embedding_model  # type: ignore[attr-defined]
        data_dir = small_test_files[0].parent
        pipeline.ingest(data_dir, save=False)

        chunks = list(pipeline.query_stream("报销流程是什么？", k=2))
        assert len(chunks) >= 1
        assert "".join(chunks)

    def test_load_index_round_trip(
        self, small_test_files, test_settings, embedding_model: EmbeddingModel
    ):
        # 1) 第一个 pipeline ingest + save
        p1 = RAGPipeline(test_settings)
        p1._embedding = embedding_model  # type: ignore[attr-defined]
        data_dir = small_test_files[0].parent
        n = p1.ingest(data_dir, save=True)
        assert p1.is_ready

        # 2) 第二个 pipeline 从磁盘加载
        p2 = RAGPipeline(test_settings)
        p2._embedding = embedding_model  # type: ignore[attr-defined]
        p2.load_index()
        assert p2.is_ready
        assert p2.chunk_count == n

        # 3) 检索结果应可用
        r = p2.query("假期相关", k=2)
        assert r["answer"]


# ====== embed_query 独立 ======
class TestEmbedQueryStandalone:
    def test_embed_query_works_without_ingest(self, test_settings):
        pipeline = RAGPipeline(test_settings)
        vec = pipeline.embed_query("hello world")
        assert len(vec) == 1024


# ====== 守卫 ======
class TestPipelineGuards:
    def test_initial_state_not_ready(self, test_settings):
        p = RAGPipeline(test_settings)
        assert not p.is_ready
        assert p.chunk_count == 0

    def test_query_before_init_raises(self, test_settings):
        p = RAGPipeline(test_settings)
        with pytest.raises(RuntimeError, match="未初始化"):
            p.query("test")

    def test_load_missing_path_raises(self, test_settings, tmp_path):
        p = RAGPipeline(test_settings)
        with pytest.raises(FileNotFoundError):
            p.load_index(tmp_path / "never_exists")


# ====== 用 loaders + splitters + embedding_model 链式测试（不通过 pipeline）=====
class TestLoadersSplittersChain:
    """验证从原始文件到 chunk 的端到端流转。"""

    def test_load_split_pipeline_produces_chunks(self, small_test_files, embedding_model: EmbeddingModel):
        data_dir = small_test_files[0].parent
        docs = load_documents(data_dir)
        assert len(docs) >= len(small_test_files)

        chunks = split_documents(docs, chunk_size=300, chunk_overlap=30)
        assert len(chunks) > 0
        # 每个 chunk 都应有 source 和 chunk_id
        for c in chunks:
            assert "source" in c.metadata
            assert "chunk_id" in c.metadata
