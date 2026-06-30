"""FAISS 向量库：基于 langchain_community.vectorstores.FAISS 封装。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .embeddings import EmbeddingModel


class FaissStore:
    """
    FAISS 向量库封装。

    内部用 LangChain FAISS（默认 IndexFlatL2）。score 为 L2 距离（越小越相似）。
    """

    def __init__(
        self,
        embeddings: EmbeddingModel,
        vs: Optional[FAISS] = None,
    ) -> None:
        self._embeddings = embeddings
        self._vs = vs  # 内部 LangChain FAISS 实例

    # ====== 属性 ======
    @property
    def size(self) -> int:
        """索引中的向量数量。未构建/未加载时为 0。"""
        if self._vs is None:
            return 0
        return self._vs.index.ntotal

    @property
    def dimension(self) -> int:
        """向量维度（来自 EmbeddingModel）。"""
        return self._embeddings.dimension

    @property
    def is_ready(self) -> bool:
        """索引是否已构建/加载。"""
        return self._vs is not None

    # ====== 构建 / 加载 / 保存 ======
    @classmethod
    def from_documents(
        cls,
        docs: list[Document],
        embeddings: EmbeddingModel,
    ) -> "FaissStore":
        """
        从 Document 列表构建索引。

        Args:
            docs: LangChain Document 列表（通常来自 app.splitters.split_documents）。
            embeddings: EmbeddingModel 实例。

        Returns:
            FaissStore

        Raises:
            ValueError: docs 为空。
            ConnectionError/RuntimeError: Embedding 失败。
        """
        if not docs:
            raise ValueError("docs 不能为空，至少需要 1 个 Document")

        vs = FAISS.from_documents(docs, embeddings.embeddings)
        return cls(embeddings, vs)

    @classmethod
    def load(cls, path: Union[str, Path], embeddings: EmbeddingModel) -> "FaissStore":
        """
        从本地路径加载索引（FAISS 文件 + LangChain metadata pkl）。

        Args:
            path: 索引目录路径（save_local 时使用的路径）。
            embeddings: EmbeddingModel 实例（维度必须与索引一致）。

        Returns:
            FaissStore

        Raises:
            FileNotFoundError: 路径不存在或缺少 index.faiss / index.pkl。
            RuntimeError: 加载失败（pkl 损坏 / 维度不匹配）。
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"索引路径不存在：{path}")

        # 预检查关键文件（避免直接调用 faiss 报难懂的 C++ 错误）
        index_file = path / "index.faiss"
        pkl_file = path / "index.pkl"
        if not index_file.exists() or not pkl_file.exists():
            raise FileNotFoundError(
                f"索引目录缺少必要文件：{path}\n"
                f"  期望：index.faiss + index.pkl\n"
                f"  实际：index.faiss={index_file.exists()}, index.pkl={pkl_file.exists()}\n"
                f"  提示：先调用 ingest() 构建索引"
            )

        try:
            vs = FAISS.load_local(
                str(path),
                embeddings.embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as e:
            raise RuntimeError(
                f"加载 FAISS 索引失败：{path}\n"
                f"  可能原因：1) index.pkl 损坏  2) embedding 模型维度不匹配\n"
                f"  原始错误：{e}"
            ) from e

        return cls(embeddings, vs)

    def save(self, path: Union[str, Path]) -> None:
        """
        保存索引到本地（生成 index.faiss + index.pkl）。

        Raises:
            RuntimeError: 索引未构建/未加载。
        """
        if self._vs is None:
            raise RuntimeError("索引为空，无法保存。请先 from_documents() 或 load()。")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._vs.save_local(str(path))

    # ====== 检索 ======
    def search(
        self,
        query: str,
        k: int = 4,
    ) -> list[tuple[Document, float]]:
        """
        检索 top-k。

        Args:
            query: 查询字符串。
            k: 返回数量。

        Returns:
            list[(Document, score)]，score 为 L2 距离（越小越相似）。

        Raises:
            RuntimeError: 索引未构建/未加载。
            ValueError: k <= 0。
        """
        if self._vs is None:
            raise RuntimeError("索引未构建。请先 from_documents() 或 load()。")
        if k <= 0:
            raise ValueError(f"k 必须 > 0，当前：{k}")

        hits = self._vs.similarity_search_with_score(query, k=k)
        # 把 numpy float 转成 Python float（更通用、类型一致）
        return [(doc, float(score)) for doc, score in hits]
