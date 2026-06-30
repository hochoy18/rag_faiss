"""RAG 编排：串联 loaders → splitters → embeddings → vectorstore → retriever → generator。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Optional, Union

from .config import Settings, get_settings
from .embeddings import EmbeddingModel, get_embedding_model
from .generator import Generator
from .loaders import load_documents
from .retriever import Retriever
from .splitters import split_documents
from .vectorstore import FaissStore


class RAGPipeline:
    """
    RAG 主流程编排。

    典型用法：
        pipeline = RAGPipeline()
        pipeline.ingest("./data")        # 索引（可保存到 storage/）
        result = pipeline.query("...")   # 检索 + 生成
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._embedding: Optional[EmbeddingModel] = None
        self._store: Optional[FaissStore] = None
        self._retriever: Optional[Retriever] = None
        self._generator: Optional[Generator] = None

    # ====== 属性 ======
    @property
    def is_ready(self) -> bool:
        """索引 + 生成器是否都已就绪（可执行 query）。"""
        return (
            self._retriever is not None
            and self._generator is not None
        )

    @property
    def chunk_count(self) -> int:
        """已索引的 chunk 数。"""
        return self._store.size if self._store is not None else 0

    # ====== 索引 ======
    def ingest(
        self,
        path: Union[str, Path],
        save: bool = True,
    ) -> int:
        """
        索引流程：load → split → embed → 存 FAISS（可选 save）。

        Args:
            path: 文件或目录路径。
            save: 是否持久化到 settings.faiss_index_dir。

        Returns:
            索引的 chunk 数。
        """
        # 1. load
        docs = load_documents(path)
        if not docs:
            raise ValueError(f"未加载到任何文档：{path}")

        # 2. split
        chunks = split_documents(docs)
        if not chunks:
            raise ValueError("切块后无 chunk（文档可能全为空）")

        # 3. embed + store（复用已有的 embedding，避免重复探测维度）
        if self._embedding is None:
            self._embedding = get_embedding_model()
        self._store = FaissStore.from_documents(chunks, self._embedding)
        self._retriever = Retriever(self._store, self._settings)
        self._generator = Generator(self._settings)

        # 4. save
        if save:
            self._store.save(self._settings.faiss_index_dir)

        return len(chunks)

    def load_index(self, path: Union[str, Path] | None = None) -> None:
        """
        加载已持久化的 FAISS 索引，跳过重新 embedding。

        Args:
            path: 索引目录路径。None 时用 settings.faiss_index_dir。
        """
        if path is not None:
            index_path = Path(path)
        else:
            index_path = self._settings.faiss_index_dir
        if self._embedding is None:
            self._embedding = get_embedding_model()
        self._store = FaissStore.load(index_path, self._embedding)
        self._retriever = Retriever(self._store, self._settings)
        self._generator = Generator(self._settings)

    # ====== 查询 ======
    def query(self, question: str, k: int | None = None) -> dict:
        """
        非流式 RAG 查询：retrieve → generate。

        Args:
            question: 用户问题。
            k: 检索 top-k（None 时用 settings.top_k）。

        Returns:
            {
                "answer": "...",
                "sources": [
                    {"content": "...", "metadata": {...}, "score": 0.25},
                    ...
                ],
            }

        Raises:
            RuntimeError: pipeline 未初始化（先 ingest 或 load_index）。
        """
        self._ensure_ready()
        hits = self._retriever.retrieve(question, k=k)  # type: ignore[union-attr]
        docs = [doc for doc, _ in hits]
        answer = self._generator.generate(question, docs)  # type: ignore[union-attr]

        return {
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score),
                }
                for doc, score in hits
            ],
        }

    def query_stream(
        self,
        question: str,
        k: int | None = None,
    ) -> Iterator[str]:
        """
        流式 RAG 查询：retrieve → 逐 chunk 生成。

        用法：
            for chunk in pipeline.query_stream("..."):
                print(chunk, end="", flush=True)
        """
        self._ensure_ready()
        hits = self._retriever.retrieve(question, k=k)  # type: ignore[union-attr]
        docs = [doc for doc, _ in hits]
        yield from self._generator.generate_stream(question, docs)  # type: ignore[union-attr]

    # ====== 调试用 ======
    def embed_query(self, text: str) -> list[float]:
        """
        单独 embed 一条文本（调试 embedding 模型用，不依赖索引）。

        首次调用时会初始化 EmbeddingModel（探测维度），之后复用。
        """
        if self._embedding is None:
            self._embedding = get_embedding_model()
        return self._embedding.embed_query(text)

    # ====== 内部 ======
    def _ensure_ready(self) -> None:
        if self._retriever is None:
            raise RuntimeError(
                "Pipeline 未初始化。请先调用 ingest(path) 建索引，"
                "或 load_index(path) 加载已有索引。"
            )
        if self._generator is None:
            raise RuntimeError(
                "Generator 未初始化（异常状态：retriever 就绪但 generator 缺失）。"
                "请重建 pipeline。"
            )
