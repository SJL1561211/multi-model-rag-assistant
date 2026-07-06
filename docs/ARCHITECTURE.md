# Architecture & Design / 架构设计文档

> 面向面试的技术架构深度解析

---

## 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                       CLI Layer (main.py)                    │
│  models │ check │ build │ ask │ chat │ demo │ test          │
│  organize │ gen-op │ gen-jd │ gen-email                     │
└──────────────────────────┬──────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────────┐
        │                  │                       │
┌───────▼────────┐ ┌──────▼──────────┐ ┌─────────▼──────────┐
│  MODEL LAYER   │ │  PROMPT LAYER   │ │   RAG LAYER        │
│ ───────────────│ │ ─────────────── │ │ ─────────────────── │
│ ModelFactory   │ │ PromptLibrary   │ │ DocumentLoader     │
│  ├─ OpenAI     │ │ PromptTemplate  │ │ TextChunker        │
│  ├─ Zhipu      │ │ PromptScorer    │ │ EmbeddingManager   │
│  ├─ Qwen       │ │ PromptComparator│ │ VectorStoreManager │
│  ├─ DeepSeek   │ │ PromptOptimizer │ │ RAGPipeline        │
│  └─ Doubao     │ │                 │ │                    │
└───────┬────────┘ └──────┬──────────┘ └─────────┬──────────┘
        │                 │                       │
        └─────────────────┼───────────────────────┘
                          │
               ┌──────────▼──────────┐
               │  BUSINESS LAYER      │
               │ ──────────────────── │
               │ DocumentOrganizer   │
               │ KnowledgeQA         │
               │ ContentGenerator    │
               └──────────┬──────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                  │
┌───────▼────────┐ ┌─────▼────────┐ ┌───────▼──────────┐
│  CONFIG        │ │   UTILS      │ │   TEMPLATES      │
│ ────────────── │ │ ──────────── │ │ ──────────────── │
│ Settings       │ │ Validators   │ │ Prompt Library   │
│ Provider Config│ │ Formatters   │ │ (6 Scenarios)    │
│ Key Management │ │ Logger       │ │                  │
└────────────────┘ └──────────────┘ └──────────────────┘
```

---

## 设计模式一览

| 模式 | 应用位置 | 解决的问题 |
|------|---------|-----------|
| **工厂模式** | `ModelFactory.create_llm()` | 5 个 Provider 统一创建，新增只需加配置 |
| **适配器模式** | `ModelFactory.invoke()` | 将不同 SDK 适配为统一的 `UnifiedResponse` |
| **单例模式** | `Settings` | 全局配置只加载一次 |
| **模板方法** | `PromptTemplate.format()` | 定义 Prompt 结构，具体场景填空 |
| **策略模式** | `PromptScorer / ContentGenerator` | 不同评分策略/生成策略可插拔 |
| **管道模式** | `RAGPipeline` | 文档 → 分块 → Embedding → 检索 → 生成 |

---

## RAG 数据流详解

```
                     ┌─────────────────┐
                     │  User Question  │
                     └────────┬────────┘
                              │
              ┌───────────────▼───────────────┐
              │  Query Embedding              │
              │  (same model as doc embedding)│
              └───────────────┬───────────────┘
                              │
              ┌───────────────▼───────────────┐
              │  FAISS Similarity Search      │
              │  - Cosine Similarity          │
              │  - Top-K Retrieval            │
              │  - Score Threshold Filter     │
              └───────────────┬───────────────┘
                              │
              ┌───────────────▼───────────────┐
              │  Retrieved Documents (Top-K)  │
              │  with metadata:               │
              │    - source file name         │
              │    - page number              │
              │    - similarity score         │
              └───────────────┬───────────────┘
                              │
              ┌───────────────▼───────────────┐
              │  Context Assembly             │
              │  format_docs() -> str         │
              │  truncate if > max_length     │
              └───────────────┬───────────────┘
                              │
              ┌───────────────▼───────────────┐
              │  Prompt Construction          │
              │  System Prompt + Context      │
              │  + User Question              │
              └───────────────┬───────────────┘
                              │
              ┌───────────────▼───────────────┐
              │  LLM Generation               │
              │  (streaming optional)         │
              └───────────────┬───────────────┘
                              │
                     ┌────────▼────────┐
                     │    Answer       │
                     └─────────────────┘
```

### 建库流程

```
PDF/TXT/DOCX/MD
      │
      ▼
DocumentLoader (按后缀匹配 Loader)
      │
      ▼
RecursiveCharacterTextSplitter
  - \n\n → \n → 。→ ；→ ，→ 字符
      │
      ▼
OpenAIEmbeddings (multi-provider)
      │
      ▼
FAISS.from_documents() → save_local()
      │
      ▼
 data/vector_store/index.faiss
```

---

## 模块依赖图

```
main.py
  ├── config/settings.py
  ├── core/model_factory.py
  │     ├── config/settings.py
  │     ├── utils/formatters.py
  │     └── utils/validators.py
  ├── core/prompt_engine.py
  │     ├── utils/formatters.py
  │     └── (optional) model_factory.py
  ├── core/rag_engine.py
  │     ├── config/settings.py
  │     └── utils/formatters.py
  ├── core/business_service.py
  │     ├── model_factory.py
  │     ├── rag_engine.py
  │     ├── utils/formatters.py
  │     └── utils/validators.py
  └── utils/
        ├── formatters.py
        ├── validators.py
        └── logger.py
```

**依赖原则**: 无循环依赖, `config` 和 `utils` 是底层, `core/*` 之间通过延迟导入避免循环。

---

## 重试与容错

```
API Call
    │
    ▼
try:
    client.chat.completions.create(...)
except APITimeoutError:
    └─ tenacity.retry(
         stop=stop_after_attempt(3),
         wait=wait_exponential(multiplier=1, min=1, max=30),
         retry=retry_if_exception_type((
             APITimeoutError,
             RateLimitError,
             ConnectionError,
         ))
       )
```

---

## 安全设计

1. **API Key 脱敏**: 所有日志/诊断输出自动 `sk-abc...xyz`
2. **占位符检测**: 拒绝 `your-` / `sk-your-` / `xxx` 等示例 Key
3. **.gitignore**: `.env` 不被提交
4. **配置导出**: `export_config(safe=True)` 不含明文 Key
5. **输入校验**: `validators.py` 对所有用户输入进行 sanitize

---

[← Back to README](../README.md)
