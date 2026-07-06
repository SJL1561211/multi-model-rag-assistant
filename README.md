<div align="center">

<img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" alt="Python">
<img src="https://img.shields.io/badge/LangChain-0.3+-green?logo=langchain" alt="LangChain">
<img src="https://img.shields.io/badge/FAISS-1.9+-orange" alt="FAISS">
<img src="https://img.shields.io/badge/Tests-6/6_passed-brightgreen" alt="Tests">
<img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">

# 🤖 Multi-Model RAG Intelligent Office Assistant

### 多模型 RAG 智能办公助手 — AI 大模型应用开发实习岗作品

</div>

---

## 📌 项目定位

本项目是一个**面向 AI 大模型应用开发实习岗位**的完整开源作品。从 **多模型统一调用** → **Prompt 精细化工程** → **RAG 知识库搭建** → **业务场景落地**四大维度，完整展示了 AI 应用开发工程师所需的核心工程能力。

> **直接对标 JD 关键词**: LangChain、RAG、FAISS、Prompt Engineering、多模型适配、大模型 API 调用、文档解析、向量检索、Python 工程化

---

## 🎯 四大核心能力 (对标 JD)

| 能力维度 | 项目体现 | 对标岗位要求 |
|---------|---------|-------------|
| 🔌 **多模型统一调用** | 5 模型工厂模式适配 (GPT/GLM/Qwen/DeepSeek/豆包) | "熟悉主流大模型 API 调用" |
| 🎨 **Prompt 工程** | 6 套场景模板 + 自动评分 + A/B 对比 + 迭代优化 | "具备 Prompt Engineering 能力" |
| 📚 **RAG 搭建** | PDF/TXT/DOCX/MD → FAISS → 精准问答 + 抗幻觉 | "有 RAG 项目经验" |
| 💼 **业务落地** | 文档整理 / 知识问答 / 批量内容生成 | "能将 AI 落地到业务场景" |

---

## 🏗 技术架构

```text
                          ┌────────────────────────┐
                          │    CLI (12 commands)    │
                          │   main.py + scripts/    │
                          └───────────┬────────────┘
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         │                            │                             │
  ┌──────▼──────┐   ┌───────────────▼──┐   ┌──────────────────────▼──┐
  │  MODULE 1   │   │    MODULE 2      │   │       MODULE 3          │
  │ Model Layer │   │  Prompt Layer    │   │      RAG Layer          │
  ├─────────────┤   ├─────────────────┤   ├─────────────────────────┤
  │ ModelFactory│   │ PromptLibrary    │   │ DocumentLoader (4格式)  │
  │ ├─ OpenAI   │   │ PromptScorer     │   │ TextChunker (语义分块)  │
  │ ├─ Zhipu    │   │ PromptComparator │   │ EmbeddingManager        │
  │ ├─ Qwen     │   │ PromptOptimizer  │   │ VectorStoreManager(FAISS)│
  │ ├─ DeepSeek │   │ 6 Scene Templates│   │ RAGPipeline (完整管线)  │
  │ └─ Doubao   │   │                  │   │                         │
  └──────┬──────┘   └───────┬──────────┘   └───────────┬─────────────┘
         │                  │                           │
         └──────────────────┼───────────────────────────┘
                            │
                   ┌────────▼────────┐
                   │   MODULE 4      │
                   │ Business Layer  │
                   ├─────────────────┤
                   │ DocumentOrganizer│  ← 文档整理/邮件/报销
                   │ KnowledgeQA      │  ← 私有知识库问答
                   │ ContentGenerator │  ← 运营/招聘/邮件生成
                   └────────┬────────┘
                            │
              ┌─────────────┼─────────────┐
              │             │              │
        ┌─────▼────┐  ┌────▼─────┐  ┌─────▼──────┐
        │  CONFIG  │  │  UTILS   │  │  TEMPLATES │
        │ 安全增强  │  │ 格式化   │  │  Prompt库  │
        └──────────┘  └──────────┘  └────────────┘
```

---

## ✨ 技术亮点

### 1. 多模型统一适配 (工厂模式 + 适配器模式)
- 5 个 Provider 统一 `OpenAI-compatible` 协议
- 新增模型只需添加配置，不改调用代码
- 指数退避重试 + 超时控制 + 错误隔离

### 2. Prompt 工程体系
- **四层 Prompt 设计**: 角色 → 能力 → 格式 → 边界
- **LLM-as-Judge 评分**: 清晰度/完整性/可用性 三维自动评估
- **A/B 对比**: 多个 Prompt 同题对比，自动排名
- **迭代优化**: 评分 → 问题诊断 → 改进 → 再评分 闭环

### 3. RAG 知识库
- 中英文语义分块 (RecursiveCharacterTextSplitter + 中文标点感知)
- FAISS 本地向量存储，零外部依赖
- **抗幻觉三机制**: 来源强制引用 + 低分阈值过滤 + 诚实拒答

### 4. 工程化细节
- API Key 脱敏 (日志安全)
- 占位符检测 (拒绝示例 Key)
- 统一 `UnifiedResponse` 返回格式
- Rich 终端美化 + 流式输出
- 完整测试覆盖 (6 个模块测试 + 3 个场景测试)

---

## 🚀 快速开始

```bash
# 1. 克隆
git clone https://github.com/YOUR_USERNAME/multi-model-rag-assistant.git
cd multi-model-rag-assistant

# 2. 安装
pip install -r requirements.txt

# 3. 配置 (编辑 .env，填入至少一个 API Key)
cp .env.example .env

# 4. 验证
python tests/test_all.py          # 6/6 tests passed

# 5. 体验
python scripts/run_demo.py        # 一键跑全部演示
python main.py chat               # 交互式对话
```

📖 详细教程: [安装指南](docs/INSTALL.md) | [使用教程](docs/TUTORIAL.md) | [架构设计](docs/ARCHITECTURE.md)

---

## 📊 功能演示

### 多模型对比

```text
$ python tests/test_model_compare.py

┌──────────────────────────────────────────────────────┐
│ Model Comparison Summary                             │
├──────────┬─────────────┬────────────┬────────────────┤
│ Provider │ Avg Latency │ Avg Tokens │ Avg Score      │
├──────────┼─────────────┼────────────┼────────────────┤
│ deepseek │ 850ms       │ 320        │ 8.5/10         │
│ zhipu    │ 720ms       │ 380        │ 8.2/10         │
│ qwen     │ 910ms       │ 290        │ 8.0/10         │
└──────────┴─────────────┴────────────┴────────────────┘

Best Overall: deepseek (Score: 8.5/10, Latency: 850ms)
```

### Prompt 优化效果

```text
$ python tests/test_prompt_compare.py

┌────────────────────────────────────────────────────────────────┐
│ Prompt Comparison Results                                      │
├────────────┬─────────┬────────────┬──────────┬─────────────────┤
│ Prompt     │ Clarity │ Completeness│ Usability │ Total          │
├────────────┼─────────┼────────────┼──────────┼─────────────────┤
│ [1st] 优化版 │ 9.0    │ 8.5        │ 9.0      │ 8.8/10         │
│ [2nd] 改进版 │ 7.0    │ 7.5        │ 7.0      │ 7.2/10         │
│ [3rd] 基线版 │ 4.0    │ 5.0        │ 4.0      │ 4.3/10         │
└────────────┴─────────┴────────────┴──────────┴─────────────────┘

Key Insight: 详细的 Prompt 工程能提升 ~100% 的输出质量
```

### RAG 知识库问答

```text
$ python main.py ask "公司年假有多少天？"

🤖 回答:

根据公司考勤制度 [来源: company_policy.txt]:
- 入职满 1 年: 5 天
- 入职满 3 年: 10 天
- 入职满 5 年: 15 天
注意: 年假须在当年内使用完毕，不可累积至下一年。
```

### 抗幻觉验证

```text
$ python main.py ask "公司股票期权怎么分配？"

🤖 回答:
根据现有资料，无法回答该问题。所提供的文档中不包含股票期权相关的内容。
建议联系 HR 部门获取相关信息。
```

### AI 文档整理

```text
$ python main.py organize "张三2024.1入职前端15K 13800138000"

输入: 杂乱无序的一句话
输出: 结构化的 Markdown 文档 (自动提取标题/表格/关键信息)
```

### 内容批量生成

```text
$ python main.py gen-jd "招Python后端 熟悉FastAPI和LangChain 2年+经验"

→ 生成完整的 JD: 岗位亮点 → 职责 → 要求 → 加分项 → 我们提供 → 申请方式
```

---

## 📁 项目结构

```text
multi-model-rag-assistant/
│
├── config/
│   └── settings.py              # 配置中心 (5 Provider + 安全特性 + 诊断)
│
├── core/                         # ═══ 4 大核心模块 ═══
│   ├── model_factory.py         # [M1] 多模型统一调用框架 (489行)
│   ├── prompt_engine.py         # [M2] Prompt 工程系统 (843行)
│   ├── rag_engine.py            # [M3] RAG 知识库引擎 (617行)
│   └── business_service.py      # [M4] 业务场景落地 (692行)
│
├── utils/                        # 工具层
│   ├── formatters.py            # UnifiedResponse + Rich 终端
│   ├── validators.py            # 输入校验 + 安全检测
│   └── logger.py                # 日志管理
│
├── templates/                    # Prompt 模板管理
├── docs/                         # 📖 文档中心
│   ├── INSTALL.md               # 安装教程
│   ├── TUTORIAL.md              # 使用教程
│   └── ARCHITECTURE.md          # 架构设计文档
│
├── tests/                        # 🧪 测试套件
│   ├── test_all.py              # 核心模块测试 (6/6)
│   ├── test_model_compare.py    # 多模型效果对比
│   ├── test_prompt_compare.py   # Prompt 优化对比
│   └── test_rag_demo.py         # RAG 知识库演示
│
├── scripts/                      # 🛠 辅助脚本
│   ├── run_demo.py              # 一键演示
│   └── setup.sh                 # 一键安装
│
├── data/knowledge_base/          # 📂 文档目录 (放 PDF/TXT/DOCX/MD)
├── main.py                       # 🚀 CLI 入口 (12 个子命令)
├── requirements.txt
├── .env.example                  # 配置模板 (5 个 Provider)
├── .gitignore
└── README.md
```

---

## 💡 面试必问 & 回答思路

### Q1: 为什么用工厂模式统一多个模型？

> **回答**: 5 个 Provider (OpenAI/智谱/千问/DeepSeek/豆包) 如果逐个写 if-else，扩展一个模型要改所有调用点。工厂模式把**创建逻辑封装在工厂类中**，新增模型只需在 `PROVIDER_CONFIG` 字典加一行配置。同时利用 OpenAI-compatible 协议（大部分国产模型都兼容），用同一套 SDK 适配所有 Provider。这体现了**开闭原则**——对扩展开放，对修改封闭。

### Q2: 你的 Prompt 工程是怎么做的？

> **回答**: 我设计了**四层 Prompt 结构**：角色设定 → 能力描述 → 输出格式约束 → 边界规则（防幻觉）。还实现了**自动化评分系统**：用另一个 LLM 作为评判者，在清晰度/完整性/可用性三个维度打分。更进一步，做了**迭代优化闭环**：评分 → LLM 分析问题 → 生成改进版 Prompt → 再评分，直到达到目标分数。

### Q3: RAG 怎么做？chunk_size 和 overlap 怎么选？

> **回答**: 全流程是 Load → Split → Embed → Store → Retrieve → Generate。chunk_size 我默认设 1000，这是个经验值 — 太小语义不完整（检索碎片化），太大检索精度下降（噪声多）。overlap=200 是为了**防止关键信息被截断在分块边界**。实际中我会根据文档类型调整：FAQ 用 500、长文档用 1000-1500。

### Q4: 如何防止 RAG 幻觉？

> **回答**: 三重机制：(1) **来源强制引用** — Prompt 要求每个答案标注来源；(2) **低分阈值过滤** — FAISS similarity < 0.5 的文档不进入上下文；(3) **诚实拒答** — Prompt 里明确要求"资料不足时说不知道"，避免模型瞎编。

### Q5: 这个项目有什么技术难点？

> **回答**: (1) 不同 Provider 的 API 差异 — 用 OpenAI-compatible 协议统一，但智谱/千问的某些参数名不同，需要适配；(2) 中文分块 — 标准 TextSplitter 按英文标点分割，中文需要自定义分隔符列表加入 。！？；(3) FAISS 持久化 — 需要管理索引的增量更新和版本一致性；(4) Prompt 优化的量化评估 — 用 LLM-as-Judge 实现自动化评分，避免人工评估的主观性。

### Q6: 如果要部署到生产环境，还需要做什么？

> **回答**: (1) FAISS 升级到 Milvus 做分布式向量检索；(2) 加入 Redis 缓存热点问答；(3) 混合检索 BM25+向量；(4) 加入 Rerank 模型；(5) 接入 LangSmith 做可观测性；(6) 加入 API 网关和限流；(7) 异步任务队列处理批量文档。

---

## 📈 模型对比速查

| 模型 | 速度 | 中文能力 | 价格 | 推荐场景 |
|------|------|---------|------|---------|
| DeepSeek-Chat | ⚡快 | ★★★★☆ | 💰低 | 性价比首选 |
| GLM-4-Flash | ⚡快 | ★★★★★ | 🆓免费 | 中文场景 |
| Qwen-Turbo | ⚡快 | ★★★★★ | 💰低 | 阿里云生态 |
| GPT-4o-Mini | 🐢中 | ★★★★☆ | 💰💰中 | 综合最强 |
| 豆包-Pro | ⚡快 | ★★★★★ | 💰低 | 字节生态 |

---

## 🔮 扩展路线图

| 阶段 | 规划 | 状态 |
|------|------|------|
| Phase 1 | 核心四模块 + CLI | ✅ 已完成 |
| Phase 2 | 多轮对话记忆 | 🔲 规划中 |
| Phase 3 | RAGAS 评估 + 混合检索 (BM25 + Vector) | 🔲 规划中 |
| Phase 4 | ReAct Agent (搜索/计算/数据库) | 🔲 规划中 |
| Phase 5 | Streamlit/Chainlit Web UI | 🔲 规划中 |
| Phase 6 | LangFuse 可观测性 + Docker 部署 | 🔲 规划中 |

---

## 👤 关于作者

本项目为 AI 大模型应用开发实习岗位求职作品。

**技能标签**: `Python` `LangChain` `RAG` `Prompt Engineering` `FAISS` `多模型适配` `API 开发`

---

## 📄 License

MIT License — 欢迎 Star ⭐ / Fork / PR

---

<div align="center">

**[⬆ 回到顶部](#-multi-model-rag-intelligent-office-assistant)**

</div>
