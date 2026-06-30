"""全局配置：从 .env 读 LLM / Ollama / FAISS / 切块参数。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """项目全局配置，字段对应 .env 中的同名变量。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ====== LLM（MiniMax-M3，走 OpenAI 兼容协议）======
    llm_base_url: str = Field(
        default="https://api.minimaxi.com/v1",
        description="LLM API base URL",
    )
    llm_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="LLM API key",
    )
    llm_model: str = Field(
        default="MiniMax-M3",
        description="LLM 模型名",
    )

    # ====== Embedding（Ollama 本地部署）======
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama 服务地址",
    )
    ollama_embedding_model: str = Field(
        default="andersc/qwen3-embedding:0.6b",
        description="Ollama embedding 模型",
    )

    # ====== 向量库 & 切块 ======
    faiss_index_path: str = Field(
        default="./storage",
        description="FAISS 索引目录路径（save_local/load_local 用，里面生成 index.faiss + index.pkl）",
    )
    chunk_size: int = Field(
        default=500,
        gt=0,
        description="切块大小（字符数）",
    )
    chunk_overlap: int = Field(
        default=50,
        ge=0,
        description="切块重叠（字符数）",
    )
    top_k: int = Field(
        default=4,
        gt=0,
        description="检索 Top-K",
    )

    # ====== 工具方法 ======
    def masked_api_key(self) -> str:
        """返回脱敏后的 API key（前 4 + *** + 后 4）。"""
        raw = self.llm_api_key.get_secret_value()
        if not raw:
            return "(empty)"
        if len(raw) <= 8:
            return "***"
        return f"{raw[:4]}***{raw[-4:]}"

    @property
    def faiss_index_dir(self) -> Path:
        """
        索引目录路径。

        自动兼容：如果是 .faiss/.pkl 文件路径，取 parent 作为目录；
        否则原样当作目录返回。
        """
        p = Path(self.faiss_index_path)
        if p.suffix in (".faiss", ".pkl"):
            return p.parent
        return p

    @property
    def llm_base_url_api(self) -> str:
        """
        OpenAI 兼容协议用的 base URL（自动剥掉 /chat/completions 后缀）。

        langchain_openai.ChatOpenAI 内部会在 base_url 后追加 /chat/completions，
        所以如果 .env 写的是完整 URL（含 /v1/chat/completions），需要剥掉。
        """
        url = self.llm_base_url.rstrip("/")
        suffix = "/chat/completions"
        if url.endswith(suffix):
            url = url[: -len(suffix)]
        return url.rstrip("/")

    def check_llm_config(self) -> None:
        """启动自检：打印配置（API key 脱敏）。"""
        print("=" * 50)
        print("[LLM]")
        print(f"  model    = {self.llm_model}")
        print(f"  base_url = {self.llm_base_url_api}  (normalized)")
        print(f"  api_key  = {self.masked_api_key()}")
        print("[Embed]")
        print(f"  ollama   = {self.ollama_base_url}")
        print(f"  model    = {self.ollama_embedding_model}")
        print("[FAISS]")
        print(f"  dir      = {self.faiss_index_dir}")
        print(f"  chunk    = {self.chunk_size} (overlap {self.chunk_overlap})")
        print(f"  top_k    = {self.top_k}")
        print("=" * 50)

    def ensure_dirs(self) -> None:
        """确保 storage 目录存在。"""
        Path(self.faiss_index_path).parent.mkdir(parents=True, exist_ok=True)


# ====== 单例 ======
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取全局 Settings（懒加载，首次调用时读 .env）。"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """重置单例（测试用）。"""
    global _settings
    _settings = None
