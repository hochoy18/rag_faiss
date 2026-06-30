"""共享 pytest fixtures：data 目录、单例 embedding、临时存储路径。"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pytest

from app.config import Settings, reset_settings

# ====== 项目根目录 ======
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# 测试用文件清单（排除 87MB 的大 PDF，避免单测耗时）
TEST_FILE_NAMES = [
    "readme.md",
    "办公用品申领制度.docx",
    "公司假期制度.docx",
    "企业报销制度.docx",
    "内容公司各部门职责与关键角色联系信息汇总.pdf",
]


# ====== 路径 fixture ======
@pytest.fixture(scope="session")
def data_dir() -> Path:
    """项目 data/ 目录。"""
    assert DATA_DIR.exists(), f"data/ 目录不存在: {DATA_DIR}"
    return DATA_DIR


@pytest.fixture(scope="session")
def small_test_files(data_dir: Path) -> list[Path]:
    """适合单测的小文件列表（自动跳过缺失项）。"""
    files = [data_dir / name for name in TEST_FILE_NAMES]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        pytest.skip(f"缺少测试文件: {missing}")
    return files


@pytest.fixture(scope="session")
def md_file(data_dir: Path) -> Path:
    f = data_dir / "readme.md"
    if not f.exists():
        pytest.skip(f"缺少: {f}")
    return f


@pytest.fixture(scope="session")
def docx_file(data_dir: Path) -> Path:
    f = data_dir / "公司假期制度.docx"
    if not f.exists():
        pytest.skip(f"缺少: {f}")
    return f


@pytest.fixture(scope="session")
def pdf_file(data_dir: Path) -> Path:
    f = data_dir / "内容公司各部门职责与关键角色联系信息汇总.pdf"
    if not f.exists():
        pytest.skip(f"缺少: {f}")
    return f


@pytest.fixture
def tmp_storage(tmp_path: Path) -> Path:
    """每个测试一个临时 storage 目录（function scope，天然隔离）。"""
    return tmp_path / "storage"


@pytest.fixture
def test_settings(tmp_storage: Path) -> Settings:
    """带临时 storage 的 Settings 实例。"""
    reset_settings()
    return Settings(faiss_index_path=str(tmp_storage / "index.faiss"))


# ====== 外部依赖 fixture ======
def _ollama_alive(base_url: str) -> bool:
    try:
        urllib.request.urlopen(f"{base_url}/api/tags", timeout=2)
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def ollama_settings(data_dir: Path) -> Settings:
    """读真实 .env 的 Settings（用于 embedding 集成测试）。"""
    reset_settings()
    return Settings()


@pytest.fixture(scope="session")
def embedding_model(ollama_settings: Settings):
    """全局共享 EmbeddingModel（session scope，探测维度只跑一次）。

    跳过条件：Ollama 未启动 或 探测维度失败。
    """
    from app.embeddings import EmbeddingModel

    if not _ollama_alive(ollama_settings.ollama_base_url):
        pytest.skip(f"Ollama 未启动: {ollama_settings.ollama_base_url}")
    try:
        em = EmbeddingModel(ollama_settings)
    except Exception as e:
        pytest.skip(f"EmbeddingModel 初始化失败: {e}")
    return em


@pytest.fixture(scope="session")
def llm_settings(ollama_settings: Settings) -> Settings:
    return ollama_settings


@pytest.fixture
def generator(llm_settings: Settings):
    """Generator 实例（缺 API key 抛 pytest.skip）。"""
    from app.generator import Generator

    if not llm_settings.llm_api_key.get_secret_value():
        pytest.skip("LLM_API_KEY 未配置，跳过需要 LLM 的测试")
    return Generator(llm_settings)
