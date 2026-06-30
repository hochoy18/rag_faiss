"""Embedding：基于 langchain_ollama.OllamaEmbeddings 封装本地 Ollama 模型。"""

from __future__ import annotations

from typing import Optional

from langchain_ollama import OllamaEmbeddings

from .config import Settings, get_settings

# 探测用字符串（任意短文本都可，只为拿到维度）
_PROBE_TEXT = "dimension probe"


class EmbeddingModel:
    """Ollama Embedding 的薄封装：暴露 dimension / model_name，错误时给清晰提示。"""

    def __init__(self, settings: Settings | None = None) -> None:
        s = settings or get_settings()
        self._settings = s
        self._client = OllamaEmbeddings(
            model=s.ollama_embedding_model,
            base_url=s.ollama_base_url,
        )
        # 启动时探测维度（避免后续 silent mismatch）
        self._dimension: int = self._probe_dimension()

    # ====== 属性 ======
    @property
    def dimension(self) -> int:
        """Embedding 向量维度（首次访问时探测）。"""
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._settings.ollama_embedding_model

    @property
    def base_url(self) -> str:
        return self._settings.ollama_base_url

    @property
    def embeddings(self) -> OllamaEmbeddings:
        """底层 LangChain OllamaEmbeddings 实例（供 langchain_community.vectorstores.FAISS 等使用）。"""
        return self._client

    # ====== 核心方法 ======
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        批量 embed。空列表直接返回空。

        Raises:
            ConnectionError: Ollama 未启动或不可达。
            RuntimeError: 模型未 pull 或 embed 失败。
        """
        if not texts:
            return []
        try:
            return self._client.embed_documents(texts)
        except Exception as e:
            raise self._wrap_error(e, batch_size=len(texts)) from e

    def embed_query(self, text: str) -> list[float]:
        """
        单条 query embed。LangChain OllamaEmbeddings 对 query 走同一模型，
        但接口分离（部分 embedding 模型对 query/doc 有不同 prefix）。

        Raises:
            ConnectionError: Ollama 未启动或不可达。
            RuntimeError: 模型未 pull 或 embed 失败。
        """
        try:
            return self._client.embed_query(text)
        except Exception as e:
            raise self._wrap_error(e, batch_size=1) from e

    # ====== 内部 ======
    def _probe_dimension(self) -> int:
        """用一条短文本探测真实维度。失败时给出明确修复指引。"""
        try:
            vec = self._client.embed_query(_PROBE_TEXT)
        except Exception as e:
            raise RuntimeError(
                f"无法连接 Ollama 或调用 embedding 模型失败。\n"
                f"  model    = {self._settings.ollama_embedding_model}\n"
                f"  base_url = {self._settings.ollama_base_url}\n"
                f"  排查步骤：\n"
                f"    1. 确认 Ollama 已启动：  ollama serve\n"
                f"    2. 确认模型已 pull：    ollama pull {self._settings.ollama_embedding_model}\n"
                f"    3. 验证模型可跑：      ollama run {self._settings.ollama_embedding_model}\n"
                f"  原始错误：{e}"
            ) from e

        dim = len(vec)
        if dim <= 0:
            raise RuntimeError(
                f"Embedding 返回的向量维度为 0，请检查模型：{self._settings.ollama_embedding_model}"
            )
        return dim

    def _wrap_error(self, e: Exception, batch_size: int) -> Exception:
        """统一错误：区分网络/模型问题，并给出可执行建议。"""
        msg = str(e).lower()
        # 网络类错误（Ollama 未启动/不可达）
        if any(k in msg for k in ("connection", "refused", "timeout", "unreachable")):
            return ConnectionError(
                f"无法连接 Ollama 服务（{self._settings.ollama_base_url}）。\n"
                f"  请先启动：ollama serve\n"
                f"  原始错误：{e}"
            )
        # 模型类错误（未 pull / 名字错）
        if any(k in msg for k in ("model", "not found", "pull", "404")):
            return RuntimeError(
                f"Ollama 模型不可用：{self._settings.ollama_embedding_model}（batch={batch_size}）。\n"
                f"  请先拉取：ollama pull {self._settings.ollama_embedding_model}\n"
                f"  原始错误：{e}"
            )
        # 其他：原样透传
        return RuntimeError(
            f"Embedding 失败（model={self._settings.ollama_embedding_model}, batch={batch_size}）：{e}"
        )


# ====== 单例 ======
_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    """获取全局 EmbeddingModel（懒加载，首次调用时探测维度）。"""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model


def reset_embedding_model() -> None:
    """重置单例（测试 / 切换模型时用）。"""
    global _embedding_model
    _embedding_model = None
