"""文本切块：基于 LangChain RecursiveCharacterTextSplitter，中文友好。"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_settings

# 中文友好的分隔符优先级（段落 → 行 → 句 → 词 → 字）
_SEPARATORS: list[str] = [
    "\n\n",  # 段落
    "\n",    # 换行
    "。",    # 中文句号
    "！",    # 中文感叹
    "？",    # 中文问号
    "；",    # 中文分号
    "，",    # 中文逗号
    " ",     # 空格
    "",      # 字符级兜底
]


def split_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """
    将 Document 列表切分为更小的 chunk。

    Args:
        docs: 输入 Document 列表（通常来自 app.loaders.load_documents）。
        chunk_size: 块大小（字符数），None 时用 settings.chunk_size。
        chunk_overlap: 块重叠（字符数），None 时用 settings.chunk_overlap。

    Returns:
        切块后的 Document 列表，每个含 chunk_id metadata。
    """
    settings = get_settings()
    cs = chunk_size if chunk_size is not None else settings.chunk_size
    co = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cs,
        chunk_overlap=co,
        separators=_SEPARATORS,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(docs)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks
