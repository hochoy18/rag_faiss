# rag_faiss 架构设计（v0.1 as-built）

> 本文档描述项目**已实现**的架构。原始设计动机见 [uv 风险评估](#uv-风险评估保留备查)。

---

## 1. 项目目标 & 范围

`rag_faiss` 是一个**本地优先的 RAG 问答系统**，用 FAISS 做向量检索、用 Ollama 做本地 embedding、用 MiniMax-M3 做生成。

**适用场景**：
- 个人/小团队文档问答（公司制度、产品手册、学习笔记等）
- 中英文混合语料
- 离线 embedding（数据不出本地），生成走 API

**明确不在范围内**（v0.1）：
- 多用户、权限、审计
- 分布式 / 集群
- 流式索引更新（v0.1 只支持全量重建）
- 跨语种 embedding 切换
- Web UI（v0.1 仅 CLI）

---

## 2. 技术栈（as-built）

| 维度 | 选择 | 版本 | 理由 |
|------|------|------|------|
| 环境 | conda (mamba) | — | FAISS 官方推荐，C++ 依赖自动处理 |
| Python | 3.11 | — | FAISS 兼容性最好 |
| 向量库 | faiss-cpu (conda-forge) | 1.8.x | 预编译 + MKL 加速 |
| Embedding | Ollama + `andersc/qwen3-embedding:0.6b` | qwen3 | 本地、Q8 量化、1024 维、中英双语好 |
| LLM | MiniMax-M3 (OpenAI 兼容协议) | API | 用户指定 |
| LLM SDK | langchain-openai | ≥0.2 | OpenAI 协议兼容（自动剥 `/chat/completions`） |
| Ollama SDK | langchain-ollama | ≥0.2 | 官方推荐 |
| 文档加载 | langchain-community (PyPDFLoader / Docx2txtLoader / TextLoader) | ≥0.3 | 4 格式全覆盖 |
| 文本切块 | langchain-text-splitters (RecursiveCharacterTextSplitter) | ≥0.3 | 中文友好分隔符 |
| 配置 | pydantic-settings | ≥2.6 | 类型安全 + .env 读取 |
| 测试 | pytest | ≥8 | 85 个单测覆盖 |
| 代码质量 | ruff | ≥0.4 | 现代化 Python 标配 |

> **关键依赖**：`docx2txt` 是 `Docx2txtLoader` 的隐式依赖，environment.yml 必须显式列出（v0.1 初始遗漏，跑测试时发现）。

---

## 3. 目录结构（as-built）

```
rag_faiss/
├── .python-version          # Python 3.11
├── .gitignore               # 排除 storage/、data/、.env 等
├── .env.example             # 配置模板（含说明）
├── environment.yml          # conda 环境
├── pytest.ini               # pytest 配置（testpaths、markers、pythonpath）
├── main.py                  # CLI 入口（ingest + REPL）
│
├── app/                     # ⭐ 业务代码（9 个文件）
│   ├── __init__.py
│   ├── config.py            # pydantic Settings + 路径/URL 归一化
│   ├── loaders.py           # 4 格式文档加载
│   ├── splitters.py         # 中文友好切块
│   ├── embeddings.py        # Ollama EmbeddingModel 封装（探测维度）
│   ├── vectorstore.py       # FaissStore 封装（save/load/search）
│   ├── retriever.py         # Retriever（FaissStore 薄包装 + rerank 钩子）
│   ├── generator.py         # Generator（MiniMax-M3 + 流式）
│   └── pipeline.py          # RAGPipeline（编排）
│
├── tests/                   # ⭐ 单元测试（8 个文件 + conftest）
│   ├── conftest.py          # 共享 fixtures
│   ├── test_config.py
│   ├── test_loaders.py
│   ├── test_splitters.py
│   ├── test_embeddings.py
│   ├── test_vectorstore.py
│   ├── test_retriever.py
│   ├── test_generator.py
│   └── test_pipeline.py
│
├── data/                    # 待索引文档（用户自有内容）
├── storage/                 # FAISS 索引持久化（index.faiss + index.pkl）
└── docs/                    # ⭐ 项目文档
    ├── README.md            # 主说明（项目介绍、快速启动）
    ├── architecture.md      # 架构设计（本文档）
    └── testing.md           # 测试说明
```

---

## 4. 模块设计（app/）

### 4.1 `app/config.py` — 配置

**职责**：从 `.env` 读全局配置；提供路径/URL 归一化。

**关键类**：`Settings(BaseSettings)`

**关键字段**：
- LLM：`llm_base_url`、`llm_api_key` (SecretStr)、`llm_model`
- Embedding：`ollama_base_url`、`ollama_embedding_model`
- 向量库/切块：`faiss_index_path`、`chunk_size`、`chunk_overlap`、`top_k`

**关键 property**：
- `masked_api_key()` — 脱敏显示（前 4 + *** + 后 4）
- `llm_base_url_api` — **归一化**：自动剥 `/chat/completions` 后缀（兼容用户的两种写法）
- `faiss_index_dir` — **归一化**：自动剥 `.faiss`/`.pkl` 后缀（兼容文件路径和目录路径）

**设计动机**：
- 用户的 `.env` 可能写 `LLM_BASE_URL=https://api.minimaxi.com/v1/chat/completions`（MiniMax 原生 SDK 习惯），但 `langchain_openai.ChatOpenAI` 会自己拼后缀。
- 用户的 `.env` 可能写 `FAISS_INDEX_PATH=./storage/index.faiss`（直觉），但 `FAISS.save_local` 期望目录。
- 归一化在 config 层做，让 `app/` 其它模块始终拿到正确形式，无需各自处理。

**工具方法**：
- `check_llm_config()` — 启动时打印配置 banner（key 脱敏）
- `ensure_dirs()` — 确保 storage 目录存在
- `get_settings()` / `reset_settings()` — 单例（懒加载）

---

### 4.2 `app/loaders.py` — 文档加载

**职责**：统一入口加载 txt / md / pdf / docx 文件。

**关键函数**：
- `load_documents(path: str | Path) -> list[Document]`
  - 支持单文件或目录（递归扫描）
  - 自动补全 `source` metadata（绝对路径）
  - 单文件加载失败 → 抛 `ValueError` / `FileNotFoundError`
  - 目录中某文件失败 → 打印 warn，继续加载其它文件

**Loader 映射**：
| 后缀 | Loader | 依赖 |
|------|--------|------|
| `.pdf` | `PyPDFLoader` | `pypdf` |
| `.docx` | `Docx2txtLoader` | `docx2txt` + `python-docx` |
| `.txt` / `.md` | `TextLoader(autodetect_encoding=True)` | 内置 |

**显式不支持**：`.doc`（老版 Word 二进制格式兼容性差），给 ValueError 提示用户转 docx。

**已知边界**：
- 87MB 大 PDF 加载慢（PyPDF 一页一页解析）；v0.1 不优化，测试时跳过。
- 加密 PDF / 扫描件 PDF 不支持（需 OCR，超出 v0.1 范围）。

---

### 4.3 `app/splitters.py` — 文本切块

**职责**：把 Document 切成适合 embedding 的 chunk（中文友好）。

**关键函数**：`split_documents(docs, chunk_size=None, chunk_overlap=None) -> list[Document]`

**实现**：基于 LangChain `RecursiveCharacterTextSplitter`，分隔符优先级（中文友好）：
```
["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
```
段落 → 行 → 中文句末标点 → 中文逗号 → 空格 → 字符级兜底。

**Metadata**：
- 保留原 metadata（含 `source`）
- 新增 `chunk_id`（全局序号 0..N-1）

**参数**：默认从 `settings.chunk_size` (500) / `settings.chunk_overlap` (50) 读，可显式覆盖。

---

### 4.4 `app/embeddings.py` — Embedding

**职责**：封装 Ollama Embedding，探测维度，给清晰错误提示。

**关键类**：`EmbeddingModel`

**关键属性**：
- `dimension` — 启动时**探测**（避免硬编码 1024 失配）
- `model_name` / `base_url` — 配置透传
- `embeddings` — 暴露底层 `OllamaEmbeddings`（供 FAISS 等 LangChain 组件用）

**关键方法**：
- `embed(texts: list[str]) -> list[list[float]]` — 批量
- `embed_query(text: str) -> list[float]` — 单条

**工厂**：
- `get_embedding_model()` / `reset_embedding_model()` — 单例

**错误处理**：
- 网络错误（Ollama 未启动）→ `ConnectionError`，提示 `ollama serve`
- 模型错误（未 pull）→ `RuntimeError`，提示 `ollama pull <model>`
- 其它 → `RuntimeError`，原样透传

**YAGNI 决策**（v0.1）：不抽象 `EmbeddingModel` 为 ABC 配多实现。理由：单 Ollama 实现够用，等加 OpenAI / HF 等多 provider 时再重构。

---

### 4.5 `app/vectorstore.py` — FAISS 封装

**职责**：封装 LangChain FAISS，提供 save/load/search。

**关键类**：`FaissStore`

**关键属性**：
- `size` — 索引中向量数
- `dimension` — 来自 `EmbeddingModel`
- `is_ready` — 索引是否已构建/加载

**关键方法**：
- `from_documents(docs, embeddings) -> FaissStore`（classmethod）— 构建
- `load(path, embeddings) -> FaissStore`（classmethod）— 加载（含文件预检查）
- `save(path)` — 持久化（生成 `index.faiss` + `index.pkl`）
- `search(query, k) -> list[(Document, float)]` — 检索（**score 强制转 `float`**，避免 numpy 浮点类型泄漏）

**索引结构**（LangChain 默认）：
- `IndexFlatL2` — 暴力搜索，小数据集够用
- score 是 **L2 距离**（越小越相似）
- 升级路径：换 `IndexIVFFlat` / `IndexHNSWFlat`（v0.2）

**加载预检查**（v0.1 关键修复）：
- 目录不存在 → `FileNotFoundError("索引路径不存在：...")`
- 目录存在但缺 `index.faiss` / `index.pkl` → `FileNotFoundError`，提示先 `ingest()`
- 避免直接抛 faiss C++ 内部错误

**守卫**：
- 空 docs → `ValueError`
- 空索引 search/save → `RuntimeError`

---

### 4.6 `app/retriever.py` — 检索器

**职责**：在 `FaissStore` 之上做一层薄封装，预留 rerank 钩子。

**关键类**：`Retriever`

**关键方法**：
- `retrieve(query, k=None) -> list[(Document, float)]` — k 缺省时用 `settings.top_k`
- `_rerank(query, hits)` — v0.1 是 no-op；v0.2 接入 cross-encoder / bge-reranker

**设计动机**：
- 当前是 pass-through，但抽象出来有 3 个好处：
  1. 未来加 rerank 不改 pipeline
  2. 可加 filtering（按 metadata / score 阈值）
  3. 单元测试可独立 mock Retriever

---

### 4.7 `app/generator.py` — 生成

**职责**：调 MiniMax-M3（OpenAI 兼容协议）生成答案。

**关键类**：`Generator`

**关键方法**：
- `generate(query, context_docs) -> str` — 非流式，返回完整答案
- `generate_stream(query, context_docs) -> Iterator[str]` — 流式，逐 chunk yield

**Prompt 工程**（`ChatPromptTemplate` 标准化）：
```
[系统] 严格基于【参考资料】回答：
  1. 有答案时用 [1][2] 引用编号
  2. 无答案时说"参考资料中没有相关信息"
  3. 禁止编造
[用户] 【参考资料】\n{context}\n\n【用户问题】\n{question}
```

**Context 格式**：
```
[1] 来源：filename.md
正文内容...

[2] 来源：another.pdf
正文内容...
```
- 自动取 `Path(src).name` 简化路径（不暴露完整绝对路径）
- 空列表返回 `（无参考资料）` 字符串

**URL 处理**：用 `settings.llm_base_url_api`（已剥 `/chat/completions`），让 `langchain_openai` 正确拼路径。

**已知行为**：
- MiniMax-M3 默认开 reasoning 模式，输出含 `` 推理块（v0.1 直接透传，v0.2 可加 `strip_thinking` 选项）。

---

### 4.8 `app/pipeline.py` — 编排

**职责**：串联所有模块，提供 `ingest` / `query` / `query_stream` / `embed_query` 顶层 API。

**关键类**：`RAGPipeline`

**关键方法**：
- `ingest(path, save=True) -> int` — load → split → embed → store → save
- `load_index(path=None)` — 加载已有索引
- `query(question, k=None) -> dict` — retrieve → generate，返回 `{answer, sources: [{content, metadata, score}]}`
- `query_stream(question, k=None) -> Iterator[str]` — 流式
- `embed_query(text) -> list[float]` — 独立调试用

**关键属性**：`is_ready`、`chunk_count`

**Init 策略**：eager init（`ingest` 时一次性建好所有组件）。理由：
- 配置错误（如 API key 错）fail-fast，索引阶段就暴露
- 后续 `query` 无需支付组件 init 成本
- Embedding 复用：`embed_query` 调过之后再 `ingest` 会复用同一 `EmbeddingModel` 实例（避免重复探测维度）

**守卫**：
- 未初始化就 `query` → `RuntimeError`，提示先 `ingest()` 或 `load_index()`
- `load_index` 缺文件 → 透传 `FileNotFoundError`（来自 `FaissStore.load`）

---

## 5. 数据流

### 5.1 Ingest 流程

```
                  ┌─────────────────────────────────────────┐
                  │  data/  (txt/md/pdf/docx)              │
                  └──────────────┬──────────────────────────┘
                                 │ load_documents(path)
                                 ▼
                  ┌─────────────────────────────────────────┐
                  │  app/loaders.py                         │
                  │  4 格式 → list[Document]               │
                  └──────────────┬──────────────────────────┘
                                 │ split_documents(docs)
                                 ▼
                  ┌─────────────────────────────────────────┐
                  │  app/splitters.py                       │
                  │  切块 + 加 chunk_id                     │
                  └──────────────┬──────────────────────────┘
                                 │ FaissStore.from_documents(chunks, em)
                                 ▼
                  ┌─────────────────────────────────────────┐
                  │  app/vectorstore.py                     │
                  │  embed → IndexFlatL2 (1024 dim)         │
                  └──────────────┬──────────────────────────┘
                                 │ store.save(storage_dir)
                                 ▼
                  ┌─────────────────────────────────────────┐
                  │  storage/                               │
                  │  index.faiss + index.pkl                │
                  └─────────────────────────────────────────┘
```

### 5.2 Query 流程

```
   用户问题 ──► Retriever.retrieve(query, k)
                  │
                  │ 1. FaissStore.search(query, k)
                  │    → embed query (Ollama)
                  │    → FAISS 检索 top-k
                  │    → [(Document, L2_score), ...]
                  │
                  │ 2. _rerank(query, hits)  ← v0.1 no-op
                  │
                  ▼
              list[(Document, float)]
                  │
                  │ Generator.generate(query, docs)
                  │   3. _format_context(docs) → "[1] 来源：...\n正文\n\n[2] ..."
                  │   4. ChatPromptTemplate → messages
                  │   5. ChatOpenAI.invoke(messages)  ← MiniMax-M3
                  │
                  ▼
              {answer, sources: [{content, metadata, score}, ...]}
```

---

## 6. 关键设计决策

### 6.1 Conda + faiss-cpu（而非 uv）

| 维度 | conda（采用）| uv（弃用）|
|------|--------------|------------|
| faiss.ai 官方推荐 | ✅ | ❌ |
| C++ 依赖（BLAS/OpenMP） | ✅ 自动 | ❌ 需手动（macOS OpenMP 是高概率雷）|
| Intel CPU 性能 | ✅ MKL（2-3x 快）| ❌ OpenBLAS |
| 与 PyTorch 共存 | ✅ | ⚠️ libmkl 重复链接 |
| 跨平台 lock | ✅ conda-lock | ❌ uv.lock 不锁 C++ 依赖 |

**结论**：对 macOS + 单人 + RAG 学习 + 未来可能加 PyTorch 的场景，conda 更稳。

### 6.2 LangChain 0.3+ 模块化

不用一站式 `langchain`，而是按需引入：
- `langchain-core` — Document、Embeddings 等基础类型
- `langchain-community` — 各家 loader / vectorstore
- `langchain-ollama` — Ollama 集成
- `langchain-openai` — OpenAI 兼容协议
- `langchain-text-splitters` — 切块

**好处**：依赖最小化，可逐步替换为官方推荐的新集成包（`langchain-community` 计划 sunset）。

### 6.3 自定义编排 vs LangChain Chain

不直接用 `RetrievalChain` / `create_retrieval_chain`，而是 `RAGPipeline` 自管数据流。

**理由**：
- **学习目的**：看清每一步数据流
- **可定制**：可以中间插入 filter / rerank / 自定义 prompt
- **可调试**：每个组件可独立测试

**代价**：少量样板代码（vs 用 Chain 几行搞定）。

### 6.4 路径/URL 归一化（用户友好）

`config.py` 提供两个 property 吸收常见拼写差异：

| Property | 输入形式 | 输出形式 |
|----------|----------|----------|
| `llm_base_url_api` | `.../v1/chat/completions` 或 `.../v1/` | `.../v1` |
| `faiss_index_dir` | `./storage/index.faiss` 或 `./storage/` | `./storage` |

**理由**：用户可能从 MiniMax 文档复制完整 URL，或从直觉写文件路径。让 config 吸收差异，下游模块无需处理。

### 6.5 中文友好切块

分隔符优先级：`\n\n` → `\n` → `。！？；，` → ` ` → 字符级。

**理由**：
- 默认英文切块器按 `[".", "!", "?", "\n", " ", ""]` 切，中文按句号切会破坏"内容。"这种结构
- 把中文标点提到前几位，确保优先在中文语义边界切

### 6.6 Eager Init

`ingest()` 时一次性初始化所有组件（embedding / store / retriever / generator）。

**理由**：
- 配置错误（API key、embedding 模型维度）fail-fast
- 后续 `query` 无 init 开销
- `generator` 不实际调 API，只构造客户端，init 成本低

### 6.7 单例 + 探测

`get_embedding_model()` / `get_settings()` 懒加载单例。`EmbeddingModel.__init__` 启动时**探测**真实维度。

**理由**：
- 避免硬编码 1024（换模型时不匹配会 silent 失败）
- 跨测试 / 跨 pipeline 复用同一 `EmbeddingModel`，避免重复探测（~2s 开销）

---

## 7. 已知问题 & TODO

### 7.1 v0.1 已知问题

| 问题 | 严重度 | 影响 | 解决路径 |
|------|--------|------|----------|
| `langchain-community` sunset 警告 | 🟡 低 | 不影响功能，未来 LangChain 0.4+ 需迁移到独立集成包 | v0.2 跟进 |
| MiniMax-M3 输出含 `` 推理块 | 🟡 中 | UI 看到额外文本（功能正常） | v0.2 加 `strip_thinking` 参数或禁掉 reasoning mode |
| `.doc` 格式不支持 | 🟢 低 | 用户需手动转 `.docx` | 暂不解决（兼容性差） |
| 87MB 大 PDF 加载慢 | 🟡 中 | PyPDF 一页页解析 | 跳过测试；生产环境用 `pypdfium2` 或文档预处理 |
| 流式输出含推理块（开头延迟大）| 🟡 中 | 用户感知慢 | 依赖 MiniMax-M3 行为，需服务端配合 |

### 7.2 v0.2+ 路线图

- **Rerank 接入**：在 `Retriever._rerank` 接入 bge-reranker / cohere-rerank
- **大规模索引**：换 `IndexIVFFlat` 或 `IndexHNSWFlat`，加 `add_documents` 增量更新
- **多 Embedding 切换**：抽象 `EmbeddingModel` 为 ABC，配 `OpenAIEmbedding` / `HFEmbedding`
- **Web UI**：Gradio / Streamlit 单页应用
- **LangChain 0.4 迁移**：跟随官方迁移指南

---

## 8. 依赖说明

### 8.1 必须的 conda + pip 包

见 `environment.yml`：
- conda：python 3.11, faiss-cpu 1.8.*, numpy, pydantic, pydantic-settings, python-dotenv
- pip：pypdf, python-docx, **docx2txt**, ollama, openai, langchain*, ruff, pytest

### 8.2 外部服务

- **Ollama**：本地 `http://localhost:11434`，需 `ollama serve` 后台运行
- **Embedding 模型**：`ollama pull andersc/qwen3-embedding:0.6b`（首次）
- **LLM API**：MiniMax-M3 走 OpenAI 兼容协议，需 `LLM_BASE_URL` + `LLM_API_KEY`

### 8.3 .env 必需变量

```bash
# LLM
LLM_BASE_URL=https://api.minimaxi.com/v1           # 兼容带/不带 /chat/completions
LLM_API_KEY=sk-xxx
LLM_MODEL=MiniMax-M3

# Embedding
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=andersc/qwen3-embedding:0.6b

# FAISS / 切块
FAISS_INDEX_PATH=./storage                          # 兼容 ./storage/index.faiss
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=4
```

---

## 9. uv 风险评估（保留备查）

1. **OpenMP 运行时缺失** 🔴 — macOS 默认无 libomp，`import faiss` 直接报 OMP Error #15
2. **C++ 依赖不在 lock 里** 🟡 — uv.lock 只锁 PyPI 包，团队/部署会出问题
3. **与 PyTorch 混装冲突** 🟡 — pip faiss + conda torch → libmkl 重复链接
4. **Intel CPU 性能损失** 🟢 — pip 版链 OpenBLAS，Intel 上比 MKL 慢 2-3x
5. **更新滞后 + 文档惯性** 🟢 — FAISS 新版本 conda 首发，pip 滞后

---

## 10. 参考

- [README.md](README.md) — 项目主说明、快速启动
- [testing.md](testing.md) — 测试说明（markers、fixtures、添加新测试）
- [LangChain FAISS](https://python.langchain.com/docs/integrations/vectorstores/faiss)
- [FAISS wiki](https://github.com/facebookresearch/faiss/wiki)
- [Ollama Python SDK](https://github.com/ollama/ollama-python)
