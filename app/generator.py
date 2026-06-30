"""生成器：基于 langchain_openai.ChatOpenAI 调 MiniMax-M3（OpenAI 兼容协议）。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from .config import Settings, get_settings

# ====== Prompt 模板 ======
_SYSTEM_PROMPT = """你是一个精准的问答助手。请严格基于【参考资料】回答用户问题：

1. 如果参考资料包含答案信息，请用清晰、简洁的中文回答，并在引用时提及来源编号（如 [1]、[2]）。
2. 如果参考资料不包含答案信息，请明确说"参考资料中没有相关信息"，并建议用户提供更多上下文。
3. 禁止编造参考资料中不存在的事实。"""

_USER_PROMPT = """【参考资料】
{context}

【用户问题】
{question}

【你的回答】"""

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("user", _USER_PROMPT),
])


class Generator:
    """调 MiniMax-M3（OpenAI 兼容协议）生成答案。"""

    def __init__(
        self,
        settings: Settings | None = None,
        temperature: float = 0.3,
    ) -> None:
        s = settings or get_settings()
        api_key = s.llm_api_key.get_secret_value()
        if not api_key:
            raise ValueError(
                "LLM_API_KEY 未配置。请在 .env 中设置 LLM_API_KEY 后重试。"
            )

        self._settings = s
        self._llm = ChatOpenAI(
            base_url=s.llm_base_url_api,  # 自动剥 /chat/completions 后缀
            api_key=api_key,
            model=s.llm_model,
            temperature=temperature,
        )

    @property
    def model_name(self) -> str:
        return self._settings.llm_model

    # ====== 生成 ======
    def generate(
        self,
        query: str,
        context_docs: list[Document],
    ) -> str:
        """
        生成答案（非流式）。

        Args:
            query: 用户问题。
            context_docs: 检索到的 Document 列表（通常来自 Retriever.retrieve）。

        Returns:
            生成的答案文本。
        """
        messages = self._build_messages(query, context_docs)
        response = self._llm.invoke(messages)
        return response.content

    def generate_stream(
        self,
        query: str,
        context_docs: list[Document],
    ) -> Iterator[str]:
        """
        流式生成答案（逐 token 输出）。

        用法：
            for chunk in gen.generate_stream(query, docs):
                print(chunk, end="", flush=True)
        """
        messages = self._build_messages(query, context_docs)
        for chunk in self._llm.stream(messages):
            # chunk.content 在部分 chunk 上可能为空（tool_calls 等）
            content = getattr(chunk, "content", "")
            if content:
                yield content

    # ====== 内部 ======
    def _build_messages(
        self,
        query: str,
        context_docs: list[Document],
    ) -> list:
        """组装 ChatPromptTemplate 的输入并生成消息列表。"""
        context = self._format_context(context_docs)
        return _PROMPT.format_messages(context=context, question=query)

    @staticmethod
    def _format_context(docs: list[Document]) -> str:
        """把检索结果格式化为编号 + 来源 + 内容的字符串。"""
        if not docs:
            return "（无参考资料）"
        parts: list[str] = []
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source", "unknown")
            src_name = Path(src).name if src and src != "unknown" else "unknown"
            parts.append(f"[{i}] 来源：{src_name}\n{doc.page_content}")
        return "\n\n".join(parts)
