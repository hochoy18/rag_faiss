"""RAG Pipeline CLI 入口。

默认行为：ingest ./data → 进入交互式问答 REPL。
可选：--no-ingest（用已有索引）、--question（一次性问答）、--stream（流式输出）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.pipeline import RAGPipeline


def _print_sources(sources: list[dict]) -> None:
    for i, s in enumerate(sources, 1):
        src_name = Path(s["metadata"].get("source", "?")).name
        print(f"  [{i}] score={s['score']:.4f}  {src_name}")


def cmd_ingest(pipeline: RAGPipeline, path: Path) -> None:
    n = pipeline.ingest(path, save=True)
    print(f"✓ 索引完成：{n} chunks  →  {pipeline._settings.faiss_index_dir}/")  # type: ignore[attr-defined]


def cmd_query(pipeline: RAGPipeline, question: str, k: int | None) -> None:
    r = pipeline.query(question, k=k)
    print(f"\n{r['answer']}")
    if r["sources"]:
        print(f"\n[来源 ({len(r['sources'])})]")
        _print_sources(r["sources"])


def cmd_query_stream(pipeline: RAGPipeline, question: str, k: int | None) -> None:
    print()
    for chunk in pipeline.query_stream(question, k=k):
        print(chunk, end="", flush=True)
    print()


def repl(pipeline: RAGPipeline, k: int | None) -> None:
    print("\n进入问答模式（Ctrl-D / 'quit' 退出）：")
    while True:
        try:
            q = input("\nQ> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break
        cmd_query(pipeline, q, k)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RAG Pipeline（FAISS + Ollama + MiniMax-M3）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  python main.py                          # ingest ./data + 启动 REPL
  python main.py --no-ingest              # 用已有 storage/ 索引 + 启动 REPL
  python main.py -q "什么是 FAISS？"        # 一次性问答
  python main.py -q "什么是 FAISS？" --stream   # 流式输出
  python main.py --data ./docs            # 索引 docs/ 目录
        """,
    )
    parser.add_argument(
        "--data",
        default="./data",
        help="要索引的数据路径（文件或目录，默认 ./data）",
    )
    parser.add_argument(
        "--no-ingest",
        action="store_true",
        help="跳过 ingest，直接用 storage/ 已有索引",
    )
    parser.add_argument(
        "--question", "-q",
        help="一次性问答（指定后不进入 REPL）",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="流式输出（需配合 --question）",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="检索 top-k（默认 settings.top_k）",
    )
    args = parser.parse_args()

    # 1. 配置 & 自检
    settings = get_settings()
    settings.check_llm_config()
    settings.ensure_dirs()

    # 2. 建 pipeline
    pipeline = RAGPipeline(settings)

    # 3. ingest（除非 --no-ingest 或索引已存在）
    if not args.no_ingest:
        data_path = Path(args.data)
        if not data_path.exists():
            print(f"[WARN] 数据路径不存在：{data_path}，跳过 ingest（用已有索引或后续报错）")
        else:
            try:
                cmd_ingest(pipeline, data_path)
            except Exception as e:
                print(f"[ERROR] ingest 失败：{e}", file=sys.stderr)
                return 1
    else:
        # --no-ingest：尝试加载已有索引
        try:
            pipeline.load_index()
            print(f"✓ 已加载索引：{pipeline.chunk_count} chunks")
        except FileNotFoundError as e:
            print(f"[ERROR] {e}\n提示：去掉 --no-ingest 先建索引。", file=sys.stderr)
            return 1

    # 4. 问答
    if args.question:
        if args.stream:
            cmd_query_stream(pipeline, args.question, args.k)
        else:
            cmd_query(pipeline, args.question, args.k)
    else:
        if not pipeline.is_ready:
            print("[ERROR] 索引未就绪，无法问答。请先 ingest 或用 --no-ingest + 已有索引。", file=sys.stderr)
            return 1
        repl(pipeline, args.k)

    return 0


if __name__ == "__main__":
    sys.exit(main())
