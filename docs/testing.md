# 测试说明

本文档介绍 `tests/` 目录的测试组织、运行方式、标记（markers）和添加新测试的方法。

---

## 目录结构

```
tests/
├── conftest.py          # 共享 fixtures：data 路径、embedding、storage、generator
├── test_config.py       # 15 个测试：路径/URL 归一化、masked key、单例
├── test_loaders.py      # 12 个测试：4 种格式加载、错误路径、metadata
├── test_splitters.py    # 8 个测试：切块粒度、metadata、中文友好
├── test_embeddings.py   # 13 个测试：Ollama 集成（dim 探测、相似度、错误提示）
├── test_vectorstore.py  # 14 个测试：构建/检索/持久化/守卫
├── test_retriever.py    # 6 个测试：默认 k、显式 k、rerank 钩子、守卫
├── test_generator.py    # 9 个测试：context 格式化、API 守卫、generate/stream
└── test_pipeline.py     # 8 个测试：E2E（用 data/ 真实公司文档）+ 守卫
```

总计 **85 个测试**，覆盖 `app/` 全部 8 个模块（`__init__.py` 除外）。

---

## 快速开始

```bash
# 1. 激活 conda 环境
conda activate rag-faiss

# 2. 跑全部测试
pytest tests/

# 3. 跑指定文件
pytest tests/test_config.py

# 4. 跑指定测试（用 -k 模糊匹配）
pytest tests/ -k "vectorstore"

# 5. 跑指定类
pytest tests/test_embeddings.py::TestEmbed

# 6. 详细输出 + 显示 print
pytest tests/ -v -s
```

---

## Markers（标记）

`pytest.ini` 中定义了三类 marker，用于按需跳过外部依赖测试：

| Marker | 用途 | 跳过条件 |
|--------|------|----------|
| `requires_ollama` | 需要 Ollama 运行 + embedding 模型已 pull | Ollama 未启动 / 模型缺失 |
| `requires_llm` | 需要 LLM API key | `.env` 中 `LLM_API_KEY` 为空 |
| `slow` | 真实 LLM 调用，单测 >5s | （无自动跳过） |

### 用法

```bash
# 跳过 LLM 实时调用（适合 CI 跑快测）
pytest tests/ -m "not slow"

# 只跑需要 Ollama 的测试
pytest tests/ -m "requires_ollama"

# 跳过两类外部依赖，只跑纯逻辑测试
pytest tests/ -m "not requires_ollama and not requires_llm"

# 跑所有 except 慢测
pytest tests/ -m "not slow" -v
```

### 自动 skip 行为

`conftest.py` 中的 fixture 实现了**自动 skip**：

- `embedding_model` fixture：探测 Ollama / 模型失败 → `pytest.skip()`
- `generator` fixture：`LLM_API_KEY` 为空 → `pytest.skip()`

所以缺环境的开发者也能跑测试，只是被 skip 而非 fail。

---

## Fixtures（共享装置）

`conftest.py` 提供以下 fixture，所有测试文件可直接使用：

### 路径类

| Fixture | 作用域 | 作用 |
|---------|--------|------|
| `data_dir` | session | 项目 `data/` 目录 |
| `small_test_files` | session | 5 个测试用文件（1 md + 3 docx + 1 pdf，排除 87MB 大 PDF） |
| `md_file` / `docx_file` / `pdf_file` | session | 各格式代表文件（按需 skip） |
| `tmp_storage` | function | 临时 storage 目录（每个测试一个，自动隔离） |
| `test_settings` | function | 带 `tmp_storage` 的 `Settings` 实例 |

### 外部依赖类

| Fixture | 作用域 | 作用 |
|---------|--------|------|
| `ollama_settings` | session | 读真实 `.env` 的 `Settings`（用于 Ollama 集成测试） |
| `embedding_model` | session | 共享 `EmbeddingModel`（维度探测只跑一次） |
| `llm_settings` | session | 同 `ollama_settings`（LLM 测试用） |
| `generator` | function | `Generator` 实例（缺 key 自动 skip） |

### 作用域策略

- **`session` scope**：Ollama embedding 探测维度耗时 ~2s，跨测试共享避免重复
- **`function` scope**：settings、storage 路径需要每测试隔离（避免单例污染）

---

## 测试覆盖矩阵

| 模块 | 单元测试 | 集成测试 | 边界测试 |
|------|----------|----------|----------|
| `config.py` | ✅ 路径/URL 归一化、masked key | — | ✅ 单例 reset |
| `loaders.py` | ✅ 4 格式加载 | — | ✅ 缺路径/.doc/不支持后缀 |
| `splitters.py` | ✅ 切块粒度、metadata | — | ✅ 空 docs |
| `embeddings.py` | ✅ 属性、embed_query/batch | ✅ Ollama 真接口 | ✅ 坏 URL 错误提示 |
| `vectorstore.py` | ✅ from_documents/save/load | ✅ FAISS 真接口 | ✅ 空索引、缺文件 |
| `retriever.py` | ✅ retrieve/rerank | ✅ 依赖 FaissStore | ✅ 未就绪 store |
| `generator.py` | ✅ context 格式化 | ✅ MiniMax 真 API | ✅ 缺 key |
| `pipeline.py` | ✅ query 结果结构 | ✅ E2E（用 data/） | ✅ 未初始化 query |

---

## 添加新测试

### 模板

```python
# tests/test_my_module.py
from app.my_module import my_function

class TestMyFunction:
    def test_happy_path(self):
        result = my_function("input")
        assert result == "expected"
    
    def test_error_path(self):
        with pytest.raises(ValueError, match="错误信息"):
            my_function("bad")
```

### 规则

1. **命名**：测试文件 `test_<module>.py`，类 `Test<ClassName>`，方法 `test_<behavior>`
2. **断言**：用 `pytest` 内置 `assert`（不要 `unittest.TestCase`）
3. **异常**：`with pytest.raises(ExceptionType, match=regex)`
4. **Fixtures**：需要外部依赖时用 `conftest.py` 的 fixture（不要重新实现）
5. **Mark**：需要 Ollama/LLM 时加 `pytestmark = pytest.mark.requires_ollama`（模块顶部）
6. **数据**：用 `data/` 真实文件；新格式/边界场景用 `tmp_path` 造临时文件
7. **隔离**：每个测试应能独立运行，不依赖其它测试的状态

### 添加新 marker

`pytest.ini` 中加新 marker：
```ini
markers =
    requires_ollama: ...
    requires_llm: ...
    slow: ...
    my_new_marker: 描述
```

---

## CI 集成建议

```yaml
# .github/workflows/test.yml（示例）
- name: Run fast tests
  run: pytest tests/ -m "not slow" --tb=short
  
# 慢测（含真实 LLM 调用）单独跑：
- name: Run slow tests
  run: pytest tests/ -m "slow" --tb=short
  env:
    LLM_API_KEY: ${{ secrets.LLM_API_KEY }}
```

---

## 已知问题

- **`langchain-community` 弃用警告**：测试输出中有 1 条 deprecation warning，不影响功能。未来 LangChain 0.4+ 迁移后消除。
- **依赖外部服务**：`requires_ollama` / `requires_llm` 测试需要真实服务可用，CI 环境需 mock 或预启动。
- **真实 LLM 测试不稳定**：测试中"答案应包含 [1]"等断言对模型版本敏感，模型升级后可能需要调整。
