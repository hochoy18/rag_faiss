"""app/config.py 单元测试。"""

from __future__ import annotations

import pytest

from app.config import Settings, get_settings, reset_settings


# ====== faiss_index_dir 路径归一化 ======
class TestFaissIndexDir:
    def test_file_path_strips_faiss_suffix(self):
        s = Settings(faiss_index_path="./storage/index.faiss")
        assert s.faiss_index_dir.name == "storage"

    def test_file_path_strips_pkl_suffix(self):
        s = Settings(faiss_index_path="./storage/index.pkl")
        assert s.faiss_index_dir.name == "storage"

    def test_dir_path_unchanged(self):
        s = Settings(faiss_index_path="./storage")
        assert s.faiss_index_dir.name == "storage"

    def test_absolute_path_works(self, tmp_path):
        target = tmp_path / "idx" / "index.faiss"
        s = Settings(faiss_index_path=str(target))
        assert s.faiss_index_dir == tmp_path / "idx"


# ====== llm_base_url_api URL 归一化 ======
class TestLlmBaseUrlApi:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("https://api.minimaxi.com/v1", "https://api.minimaxi.com/v1"),
            ("https://api.minimaxi.com/v1/", "https://api.minimaxi.com/v1"),
            ("https://api.minimaxi.com/v1/chat/completions", "https://api.minimaxi.com/v1"),
            ("https://api.minimaxi.com/v1/chat/completions/", "https://api.minimaxi.com/v1"),
        ],
    )
    def test_normalize(self, raw, expected):
        s = Settings(llm_base_url=raw)
        assert s.llm_base_url_api == expected


# ====== masked_api_key ======
class TestMaskedApiKey:
    def test_normal_key_shows_prefix_and_suffix(self):
        s = Settings(llm_api_key="sk-1234567890abcdef")
        masked = s.masked_api_key()
        assert masked.startswith("sk-1")
        assert masked.endswith("cdef")
        assert "***" in masked

    def test_short_key_fully_masked(self):
        s = Settings(llm_api_key="short")
        assert s.masked_api_key() == "***"

    def test_empty_key(self):
        s = Settings(llm_api_key="")
        assert s.masked_api_key() == "(empty)"


# ====== 单例 ======
class TestSettingsSingleton:
    def setup_method(self):
        reset_settings()

    def teardown_method(self):
        reset_settings()

    def test_get_settings_returns_same_instance(self):
        a = get_settings()
        b = get_settings()
        assert a is b

    def test_reset_settings_clears_singleton(self):
        a = get_settings()
        reset_settings()
        b = get_settings()
        assert a is not b

    def test_reset_when_not_init_does_not_raise(self):
        reset_settings()
        reset_settings()  # 二次 reset 不应爆
