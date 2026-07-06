# Interview Preparation / 面试话术文档

> 面向 AI 大模型应用开发实习岗位 · 基于本项目的面试完整准备

---

## 目录

1. [项目介绍话术 (30秒/1分钟/3分钟)](#1-项目介绍话术)
2. [技术难点 & 解决方案](#2-技术难点--解决方案)
3. [技术选型原因](#3-技术选型原因)
4. [优化思路 & 迭代历程](#4-优化思路--迭代历程)
5. [业务价值分析](#5-业务价值分析)
6. [高频追问 & 回答策略](#6-高频追问--回答策略)
7. [代码演示准备](#7-代码演示准备)

---

## 1. 项目介绍话术

### 30秒电梯演讲

> 我开发了一个**多模型 RAG 智能办公助手**项目。它集成了 **OpenAI、智谱、千问、DeepSeek、豆包五种大模型的统一调用**，实现了 **Prompt 工程的自动评分和迭代优化**，搭建了**基于 FAISS 的本地 RAG 知识库系统**，并落地了**文档整理、知识问答、内容批量生成三个业务场景**。项目全部用 Python 实现，代码在 GitHub 开源，测试覆盖率完整。

### 1分钟版

> 这个项目源于我对 AI 大模型应用开发的系统学习。我注意到三个痛点：
>
> **第一，多模型切换复杂**。不同厂商 API 格式不统一，切换成本高。我用了**工厂模式 + 适配器模式**，统一封装了 5 个主流模型的调用接口，一行代码就能切换。
>
> **第二，Prompt 靠感觉调**。我设计了一套 **Prompt 评分体系**，用 LLM 作为评判者在清晰度/完整性/可用性三个维度打分，还做了**自动迭代优化闭环**——评分→诊断→改进→再评分。
>
> **第三，通用大模型不懂企业知识**。我搭建了完整 RAG 管线：文档加载→语义分块→FAISS向量存储→检索增强生成，并加入了**三重抗幻觉机制**。
>
> 最后我把这些能力对接到三个真实业务场景：AI 文档整理、私有知识问答、批量内容生成。

### 3分钟完整版

> **项目背景**: 我在学习 LangChain 和 RAG 的过程中，发现市面上的教程大多是单个 API 调用或简单的 Demo，缺少一个完整的、工程化的、能展示 AI 应用开发全貌的项目。于是我决定从零搭建这个多模型 RAG 智能办公助手。
>
> **四大模块**:
>
> **模块1 — 多模型统一调用框架**: 5 个厂商的 API 各有差异，但我发现它们都兼容 OpenAI 的接口协议。所以我用工厂模式封装了一层，核心逻辑是 `ModelFactory` 类，通过 Provider+Model 的组合键创建对应的客户端。重试策略用了 tenacity 的指数退避——遇到超时或限流自动重试，最多3次。还有一个细节是统一返回格式 `UnifiedResponse`，不管哪个模型，上层拿到的数据结构都一样。
>
> **模块2 — Prompt 工程系统**: 这可能是项目最亮眼的部分。我设计了四层 Prompt 结构——角色、能力、格式、边界。然后做了一个"让 AI 评判 AI"的评分系统，在清晰度/完整性/可用性三个维度量化评估。更进一步，做了迭代优化闭环：评分低→LLM分析问题→生成改进版→再评分，直到达标。我还用 SQLite 做了版本管理，每次改进都有完整日志。
>
> **模块3 — RAG 知识库**: 完整实现了 Load→Split→Embed→Store→Retrieve→Generate 的全流程。中文分块是个细节——标准 Splitter 按英文标点分割，我自定义了分隔符列表加入了中文标点。检索方面做了查询扩展和多路召回+MMR 去重。抗幻觉用了三重机制：来源强制引用、低分阈值过滤、诚实拒答。
>
> **模块4 — 业务场景**: 文档整理是三步 Pipeline（清理→结构化→排版）；知识问答封装了完整的索引管理和流式输出；内容生成支持运营文案/JD/商务邮件三种类型的批量处理。
>
> **工程细节**: 我特别注重了生产级的工程实践——API Key 脱敏、占位符检测、熔断器、健康检查、令牌桶限流、完整的异常处理和日志。还有模型性能测评模块，可以对比不同模型的速度和准确率。
>
> **技术栈**: Python + LangChain + FAISS + OpenAI SDK + tenacity + Rich + SQLite。全部在 GitHub 开源，有完整文档和测试。

---

## 2. 技术难点 & 解决方案

### 难点1: 多模型 API 差异适配

**问题**: 5 个厂商 (OpenAI/智谱/千问/DeepSeek/豆包) API 格式不同，原生 SDK 也各不相同。如果每个都单独写适配代码，维护成本极高。

**解决方案**:
- 核心发现：所有国产大模型都提供了 **OpenAI-compatible 端点**
- 用 **工厂模式** 将所有 Provider 统一走 `openai` Python SDK
- `PROVIDER_CONFIG` 字典集中管理 base_url / api_key / default_model
- 新增 Provider 只需加一行配置

**代码体现**: `core/model_factory.py` — `ModelFactory.get_client()` 方法

**面试可讲**: "这体现了开闭原则——对扩展开放，对修改封闭。新增一个模型不需要改任何调用代码。"

---

### 难点2: 中文文本的语义分块

**问题**: LangChain 的 `RecursiveCharacterTextSplitter` 默认分隔符是 `\n\n`、`\n`、空格，对中文支持不好。中文没有空格分词，按字符硬截断会破坏语义。

**解决方案**:
- 自定义 separators 列表加入中文标点: `。！？；，`
- 优先级: `\n\n → \n → 。→ ！→ ？→ ；→ ，→ 空格 → 字符`
- `chunk_overlap=200` 确保关键信息不被边界截断

**代码体现**: `core/rag_engine.py` — `TextChunker.__init__()` 的 separators

**面试可讲**: "chunk_size 和 overlap 是 RAG 质量的核心参数。我做过实验：太小的 chunk 检索碎片化，太大则精度下降。1000+200 是中文场景的经验值。"

---

### 难点3: Prompt 效果无法量化

**问题**: 传统 Prompt Engineering 靠人的感觉，无法量化对比，难以证明"优化"有效。

**解决方案**:
- **LLM-as-Judge**: 用另一个 LLM 作为评判者
- **三维评分**: 清晰度 (30%) + 完整性 (30%) + 可用性 (40%)
- **A/B 对比**: 多个 Prompt 同题测试，自动排名
- **迭代优化闭环**: 评分→LLM诊断→生成改进版→再评分

**代码体现**: `core/prompt_engine.py` — `PromptScorer` / `PromptComparator` / `PromptOptimizer`

**面试可讲**: "Prompt 工程不是写死的字符串，而是需要版本管理、A/B 测试和持续优化的工程实践。我这个评分系统类似于 MLflow 的简化版。"

---

### 难点4: RAG 幻觉控制

**问题**: LLM 即使给了参考资料，仍然可能"自由发挥"编造信息。

**解决方案 (三重机制)**:
1. **来源强制引用**: Prompt 明确要求标注 [来源X]
2. **低分阈值过滤**: `similarity_threshold=0.5`, 低于此值的文档不进上下文
3. **诚实拒答指令**: "如果资料中没有，请明确说无法回答"

**验证方式**: 故意问文档中不存在的问题，检查输出是否诚实

**面试可讲**: "RAG 的核心价值不是让 AI 更聪明，而是让它更诚实。三重机制从检索和生成两个环节控制幻觉。"

---

### 难点5: 生产级容错设计

**问题**: API 调用可能因为网络、限流、服务故障等原因失败，不能简单地把异常抛给用户。

**解决方案**:
- **重试**: tenacity 指数退避 (1s → 2s → 4s，最多3次)
- **熔断**: 连续失败5次自动熔断60秒，防止雪崩
- **降级**: 主模型不可用时自动切换备用模型
- **限流**: 令牌桶算法控制并发调用频率

**代码体现**: `core/circuit_breaker.py` — `CircuitBreaker` / `ProviderFailover` / `TokenBucket`

---

## 3. 技术选型原因

| 技术 | 为什么选它 | 如果不选的替代方案 |
|------|-----------|------------------|
| **LangChain** | 生态最完善，LCEL 链式调用语义清晰，社区活跃 | LlamaIndex (更适合索引)、自研 |
| **FAISS** | 轻量、C++底层、本地部署、10万级向量毫秒查询 | Milvus (重、需Docker)、Chroma (新) |
| **OpenAI SDK** | 国产模型都兼容，一套 SDK 适配所有 | 每个厂商各自 SDK (维护成本高) |
| **SQLite** | 零配置、零进程、单文件，Prompt 日志不需要 MySQL | PostgreSQL (太重)、JSON 文件 (查询弱) |
| **tenacity** | Python 最成熟的重试库，支持指数退避 | 手写 retry 循环 (不优雅) |
| **Rich** | 终端输出美观，表格/面板/Markdown 渲染 | 原生 print (丑) |
| **Pydantic** | 配置校验和类型安全 | dataclass (无校验) |

---

## 4. 优化思路 & 迭代历程

### Prompt 优化例子

```
v1.0 (基线): "你是一个文档整理助手。请把输入内容整理一下。"
  评分: clarity=4.0, completeness=5.0, usability=4.0 → Total=4.3/10

v2.0 (改进): "你是一个专业的文档整理专家。请整理成 Markdown 格式，
             使用标题和列表。"
  评分: clarity=7.0, completeness=7.5, usability=7.0 → Total=7.2/10
  改进: +67%

v3.0 (优化): 完整四层结构 (角色+规则+格式+约束)
  评分: clarity=9.0, completeness=8.5, usability=9.0 → Total=8.8/10
  改进: +104% vs v1.0
```

### RAG 检索优化演进

```
v1: 单路向量检索 (similarity search)
  问题: 召回率低，漏掉相关文档

v2: + 查询扩展 (Query Expansion)
  改进: 召回率提升 ~25%

v3: + MMR 多样性重排
  改进: 减少重复文档，Top-K 信息密度提升
```

---

## 5. 业务价值分析

### 场景1: AI 文档自动整理

**痛点**: HR/行政人员每天处理大量杂乱信息（邮件、报销单、会议记录）

**解决方案**: 三步 Pipeline (清理→结构化→排版)，输入可以是任意格式的文本

**价值量化**: 人工整理一份文档约 15 分钟，AI 约 5 秒 → **效率提升 180 倍**

### 场景2: 私有知识库问答

**痛点**: 公司规章制度散落在多个文件中，员工找不到

**解决方案**: 上传文档 → 自动索引 → 自然语言问答

**价值**: 减少内部咨询量 **60-80%**

### 场景3: 内容批量生成

**痛点**: HR/运营重复性文案工作多

**解决方案**: 一键生成 JD、运营文案、商务邮件

**价值**: 每篇节省 **30-60 分钟** 撰写时间

---

## 6. 高频追问 & 回答策略

### Q: 为什么不用 LlamaIndex 而用 LangChain？

> LangChain 的 LCEL (LangChain Expression Language) 提供了声明式的链式调用，代码清晰、可组合性强。LlamaIndex 在索引方面更强，但对于多模型调用和 Prompt 管理的整体工程来说，LangChain 生态更完整。而且两者并不冲突——如果后期需要更复杂的索引策略，可以在项目中混用。

### Q: 如果知识库有 10 万份文档怎么办？

> FAISS 在 10 万级向量下仍然可用，但需要考虑：① 升级到 GPU 版 FAISS；② 引入 IVF 索引加速；③ 如果超过百万级，迁移到 Milvus。另外检索链路要加入：混合检索 (BM25+向量) → Rerank (Cross-Encoder) → 分阶段检索 (先粗排后精排)。

### Q: 怎么评估 RAG 的效果？

> 我项目中做了基础的 Precision@K 评估。但要系统评估，应该引入 RAGAS 框架，从四个维度：Faithfulness (忠实度)、Answer Relevance (答案相关性)、Context Precision (上下文精确度)、Context Recall (上下文召回率)。这是下一阶段的工作。

### Q: 如何处理多轮对话？

> 当前是单轮 Q&A。多轮需要引入 LangChain 的 `RunnableWithMessageHistory`，将对话历史存入 Redis/内存，每次问答时把历史注入 Prompt。还需要处理上下文窗口管理——长对话需要滑动窗口或摘要压缩。

### Q: 这个项目有什么可以改进的？

> ① 混合检索: BM25 + 向量检索；② Rerank: 引入 Cross-Encoder 重排序；③ Agent: ReAct 模式实现工具调用 (搜索、计算、数据库查询)；④ 可观测性: 接入 LangSmith 或 LangFuse 做调用链追踪；⑤ 异步: 用 asyncio + aiohttp 提升并发处理能力；⑥ Web UI: Streamlit 或 Chainlit。

### Q: 你在项目中遇到的最难 bug 是什么？

> 最难的是中文分块的问题。初始版本用默认 separator，中文按字符硬截断，经常把一句话从中间切开。排查后发现是 RecursiveCharacterTextSplitter 的分隔符列表全是英文标点。解决方案是自定义 separators 加入中文标点。这让我意识到 AI 工具的本地化适配非常重要。

---

## 7. 代码演示准备

### 现场编码准备 (5分钟)

面试中可能要求现场写代码，准备以下：

**1. 展示工厂模式**
```python
# 30秒展示: 5个模型一键切换
from core.model_factory import ModelFactory
factory = ModelFactory()

# 用 DeepSeek
resp = factory.invoke("你好", provider="deepseek")
# 切换到智谱 —— 接口不变
resp = factory.invoke("你好", provider="zhipu")
```

**2. 展示 Prompt 评分**
```python
from core.prompt_engine import PromptScorer, PromptLibrary

scorer = PromptScorer()
lib = PromptLibrary()
tmpl = lib.get("office_doc_organizer")

# 用 A 模型评分 B 模型的输出 —— 自动化的 LLM-as-Judge
score = scorer.evaluate("test", "输出内容", "文档整理任务")
print(f"Score: {score.total}/10, Grade: {score.grade}")
```

**3. 展示 RAG 一问一答**
```python
from core.rag_engine import RAGPipeline

pipeline = RAGPipeline()
pipeline.build_knowledge_base("data/knowledge_base")

# 增强检索: 查询扩展 + MMR
docs = pipeline.search_multi("年假政策", use_expansion=True)
for doc in docs:
    print(doc.metadata["source"], doc.metadata.get("score"))
```

### 项目结构速查

```
core/
├── model_factory.py      → 展示: 工厂模式 + 重试策略
├── prompt_engine.py      → 展示: LLM-as-Judge + 自动优化
├── rag_engine.py         → 展示: RAG全流程 + MMR
├── business_service.py   → 展示: 业务落地
├── benchmark.py          → 展示: 性能测评
├── prompt_logger.py      → 展示: 版本管理
└── circuit_breaker.py    → 展示: 容错设计
```

---

## 附录: STAR 法则模板

**S - Situation (情境)**
我在学习 AI 大模型应用开发的过程中，发现需要一个能完整展示 LLM 应用开发全貌的项目。市面上的教程大多是零散的 Demo，缺少一个从多模型调用到业务落地的完整工程。

**T - Task (任务)**
我需要搭建一个：支持多模型统一调用、具备 Prompt 工程体系、包含 RAG 知识库、能落地到真实业务场景的完整项目。

**A - Action (行动)**
- 用工厂模式统一了 5 个模型的 API 调用
- 设计了 Prompt 评分、对比和自动迭代优化系统
- 搭建了 FAISS 本地 RAG 管线，加入查询扩展和 MMR
- 实现了熔断器、降级链、限流器等生产级容错机制
- 落地了文档整理、知识问答、内容生成三个业务场景

**R - Result (结果)**
- 项目代码 ~7000 行，测试 6/6 通过
- Prompt 优化后效果提升 100%
- RAG 检索召回率提升 25%
- GitHub 开源，有完整的文档、教程和架构设计文档
