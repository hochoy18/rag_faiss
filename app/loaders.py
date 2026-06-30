"""文档加载：支持 txt / md / pdf / docx（基于 LangChain loaders）。"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

# 支持的后缀（小写）
SUPPORTED_SUFFIXES: set[str] = {".txt", ".md", ".pdf", ".docx"}


# ====== 各格式加载器 ======
def _load_pdf(p: Path) -> list[Document]:
    return PyPDFLoader(str(p)).load()


def _load_docx(p: Path) -> list[Document]:
    return Docx2txtLoader(str(p)).load()


def _load_text(p: Path) -> list[Document]:
    return TextLoader(str(p), autodetect_encoding=True).load()


_LOADER_MAP = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
}


def _load_single_file(file_path: Path) -> list[Document]:
    """加载单个文件，返回带 source metadata 的 Document 列表。"""
    suffix = file_path.suffix.lower()

    if suffix == ".doc":
        raise ValueError(
            f"暂不支持 .doc 格式（老版 Word 二进制格式兼容性差）。\n"
            f"请将文件转为 .docx 后重试：{file_path}"
        )

    if suffix not in _LOADER_MAP:
        raise ValueError(
            f"不支持的文件格式：{suffix}（{file_path}）。"
            f"支持：{sorted(SUPPORTED_SUFFIXES)}"
        )

    abs_path = str(file_path.absolute())
    docs = _LOADER_MAP[suffix](file_path)

    # 补全 source metadata（PDF loader 已自带，txt/docx 也带；这里兜底）
    for doc in docs:
        doc.metadata.setdefault("source", abs_path)

    return docs


def load_documents(path: Union[str, Path]) -> list[Document]:
    """
    加载文档。支持单文件或目录（递归扫描）。

    Args:
        path: 文件路径或目录路径。

    Returns:
        LangChain Document 列表。

    Raises:
        FileNotFoundError: 路径不存在。
        ValueError: 不支持的文件格式 / 路径类型。
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"路径不存在：{path}")

    # 单文件
    if path.is_file():
        return _load_single_file(path)

    # 目录：递归扫描支持的格式
    if not path.is_dir():
        raise ValueError(f"路径既不是文件也不是目录：{path}")

    docs: list[Document] = []
    matched_files = [
        f for f in sorted(path.rglob("*"))
        if f.is_file() and f.suffix.lower() in _LOADER_MAP
    ]

    if not matched_files:
        print(f"[WARN] 目录下未找到支持的文件（{sorted(SUPPORTED_SUFFIXES)}）：{path}")
        return docs

    for file_path in matched_files:
        try:
            docs.extend(_load_single_file(file_path))
        except Exception as e:
            print(f"[WARN] 加载失败 {file_path}: {e}")

    print(f"[INFO] 从 {path} 加载了 {len(matched_files)} 个文件，共 {len(docs)} 个 Document")
    return docs
