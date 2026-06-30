"""app/generator.py 单元测试（需要 LLM API key）。"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.config import Settings
from app.generator import Generator

pytestmark = [pytest.mark.requires_llm, pytest.mark.slow]


# ====== 静态格式化 ======
class TestFormatContext:
    def test_format_with_docs(self):
        docs = [
            Document(page_content="内容一", metadata={"source": "/abs/file.md"}),
            Document(page_content="内容二", metadata={"source": "relative.docx"}),
        ]
        ctx = Generator._format_context(docs)
        assert "[1]" in ctx
        assert "[2]" in ctx
        assert "file.md" in ctx
        assert "relative.docx" in ctx
        assert "内容一" in ctx
        assert "内容二" in ctx

    def test_format_empty_returns_placeholder(self):
        assert Generator._format_context([]) == "（无参考资料）"

    def test_format_strips_absolute_path(self):
        """只保留文件名，不暴露完整路径。"""
        docs = [Document(page_content="x", metadata={"source": "/very/long/abs/path/file.txt"})]
        ctx = Generator._format_context(docs)
        assert "/very/long" not in ctx
        assert "file.txt" in ctx

    def test_format_handles_missing_source(self):
        docs = [Document(page_content="x", metadata={})]
        ctx = Generator._format_context(docs)
        assert "unknown" in ctx


# ====== 实例化 ======
class TestGeneratorInit:
    def test_missing_api_key_raises(self):
        with pytest.raises(ValueError, match="LLM_API_KEY"):
            Generator(Settings(llm_api_key=""))

    def test_model_name_property(self, generator: Generator):
        assert generator.model_name  # 非空
        assert isinstance(generator.model_name, str)


# ====== generate / generate_stream（真实 API 调用）=====
class TestGenerate:
    def test_generate_returns_nonempty_string(self, generator: Generator):
        docs = [Document(page_content="FAISS 是向量检索库。", metadata={"source": "ml.txt"})]
        answer = generator.generate("FAISS 是什么？", docs)
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_generate_cites_source_in_answer(self, generator: Generator):
        docs = [Document(page_content="FAISS 是向量检索库。", metadata={"source": "ml.txt"})]
        answer = generator.generate("FAISS 是什么？", docs)
        # 引用编号 [1] 应在答案中
        assert "[1]" in answer

    def test_generate_stream_yields_chunks(self, generator: Generator):
        docs = [Document(page_content="RAG 是检索增强生成。", metadata={"source": "rag.txt"})]
        chunks = list(generator.generate_stream("RAG 是什么？", docs))
        assert len(chunks) >= 1
        full = "".join(chunks)
        assert len(full) > 0

    def test_empty_context_returns_disclaimer(self, generator: Generator):
        """空 context 时，模型按 prompt 规则应说"参考资料中没有相关信息"。"""
        answer = generator.generate("什么是 RAG？", [])
        assert "参考资料中" in answer or "没有" in answer
