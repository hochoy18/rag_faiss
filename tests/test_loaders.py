"""app/loaders.py 单元测试（使用 data/ 现成文件）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.loaders import SUPPORTED_SUFFIXES, load_documents


# ====== 各格式加载 ======
class TestLoadFile:
    def test_load_md_file(self, md_file: Path):
        docs = load_documents(md_file)
        assert isinstance(docs, list)
        assert len(docs) == 1
        assert docs[0].page_content
        assert "readme" in Path(docs[0].metadata["source"]).name.lower()

    def test_load_docx_file(self, docx_file: Path):
        docs = load_documents(docx_file)
        assert len(docs) == 1
        assert "假期" in docs[0].page_content or "假" in docs[0].page_content

    def test_load_pdf_file(self, pdf_file: Path):
        docs = load_documents(pdf_file)
        assert len(docs) >= 1
        assert all(d.page_content for d in docs)

    def test_load_returns_documents_with_metadata(self, md_file: Path):
        docs = load_documents(md_file)
        for doc in docs:
            assert "source" in doc.metadata
            assert Path(doc.metadata["source"]).is_absolute()


# ====== 目录加载 ======
class TestLoadDirectory:
    def test_load_directory_loads_all_supported(self, small_test_files: list[Path]):
        data_dir = small_test_files[0].parent
        docs = load_documents(data_dir)
        # 至少应等于 5（5 个测试文件，每个至少 1 个 Document）
        assert len(docs) >= len(small_test_files)

    def test_load_directory_continues_on_single_failure(
        self, small_test_files: list[Path], tmp_path: Path
    ):
        """目录里放一个不支持的格式 + 1 个正常文件，loader 不应整目录崩。"""
        data_dir = tmp_path / "mixed"
        data_dir.mkdir()
        # 复制一个 md
        (data_dir / "ok.md").write_text("# hello", encoding="utf-8")
        # 一个不支持的后缀
        (data_dir / "bad.xyz").write_text("garbage", encoding="utf-8")

        docs = load_documents(data_dir)
        assert len(docs) == 1
        assert "hello" in docs[0].page_content


# ====== 错误路径 ======
class TestLoadErrors:
    def test_missing_path_raises(self):
        with pytest.raises(FileNotFoundError, match="路径不存在"):
            load_documents("/nonexistent/path/never")

    def test_path_is_neither_file_nor_dir(self, tmp_path: Path):
        # 创建一个特殊路径（指向一个挂起的 symlink）
        link = tmp_path / "broken_link"
        try:
            link.symlink_to("/nonexistent/target")
        except (OSError, NotImplementedError):
            pytest.skip("symlink 不可用")
        with pytest.raises((FileNotFoundError, ValueError)):
            load_documents(link)

    def test_doc_format_explicit_error(self, tmp_path: Path):
        """`.doc` 老格式应给 ValueError，提示用户转 docx。"""
        fake = tmp_path / "old.doc"
        fake.write_bytes(b"\xd0\xcf\x11xe0")
        with pytest.raises(ValueError, match=r"暂不支持.*\.doc"):
            load_documents(fake)

    def test_unsupported_suffix_raises(self, tmp_path: Path):
        fake = tmp_path / "data.xyz"
        fake.write_text("hi")
        with pytest.raises(ValueError, match="不支持的文件格式"):
            load_documents(fake)


# ====== 元数据 ======
class TestMetadata:
    def test_source_is_absolute_path(self, md_file: Path):
        docs = load_documents(md_file)
        assert Path(docs[0].metadata["source"]).is_absolute()


# ====== 支持的后缀清单 ======
def test_supported_suffixes_includes_all_four():
    assert SUPPORTED_SUFFIXES == {".txt", ".md", ".pdf", ".docx"}
