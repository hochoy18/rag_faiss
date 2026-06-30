"""app/splitters.py 单元测试。"""

from __future__ import annotations

from langchain_core.documents import Document

from app.splitters import split_documents


# ====== 基础切块 ======
class TestSplitBasics:
    def test_split_short_doc_returns_single_chunk(self):
        docs = [Document(page_content="短文本。")]
        chunks = split_documents(docs, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0].page_content == "短文本。"

    def test_split_long_doc_produces_multiple_chunks(self):
        # 强制每 50 字切一次
        long_text = "第一段。" + "重复内容。" * 100
        docs = [Document(page_content=long_text)]
        chunks = split_documents(docs, chunk_size=50, chunk_overlap=10)
        assert len(chunks) > 1

    def test_empty_docs_returns_empty(self):
        assert split_documents([]) == []


# ====== Metadata ======
class TestChunkMetadata:
    def test_chunk_id_assigned_sequentially(self):
        docs = [
            Document(page_content="段落一。" * 50),
            Document(page_content="段落二。" * 50),
        ]
        chunks = split_documents(docs, chunk_size=50, chunk_overlap=10)
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert ids == list(range(len(chunks)))

    def test_source_metadata_preserved(self):
        docs = [Document(page_content="内容。" * 100, metadata={"source": "/abs/file.md", "topic": "x"})]
        chunks = split_documents(docs, chunk_size=50, chunk_overlap=10)
        for c in chunks:
            assert c.metadata["source"] == "/abs/file.md"
            assert c.metadata["topic"] == "x"


# ====== 自定义参数 ======
class TestCustomParams:
    def test_smaller_chunk_size_produces_more_chunks(self):
        text = "句子。" * 200
        docs = [Document(page_content=text)]
        big = split_documents(docs, chunk_size=500, chunk_overlap=50)
        small = split_documents(docs, chunk_size=50, chunk_overlap=10)
        assert len(small) > len(big)

    def test_settings_used_when_no_args(self, test_settings):
        from app.config import get_settings

        # 通过 settings.chunk_size 间接验证
        s = get_settings()
        text = "。" * (s.chunk_size * 3)
        docs = [Document(page_content=text)]
        chunks = split_documents(docs)
        # 至少应切出 2 段（每段 ~chunk_size）
        assert len(chunks) >= 2


# ====== 中文友好 ======
class TestChineseSplitting:
    def test_splits_on_chinese_period(self):
        # 构造 5 个完整句子，每个 20 字，强制 25 字一个 chunk
        text = "这是第一句话包含一些内容。".replace("一些", "一些" * 3) + \
               "这是第二句话包含一些内容。".replace("一些", "一些" * 3) + \
               "这是第三句话包含一些内容。".replace("一些", "一些" * 3)
        docs = [Document(page_content=text)]
        chunks = split_documents(docs, chunk_size=40, chunk_overlap=5)
        # 至少应切出 2 段
        assert len(chunks) >= 2
