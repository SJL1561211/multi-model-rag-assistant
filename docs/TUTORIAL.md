# Usage Tutorial / 使用教程

> 完整功能演示，从零到一跑通所有场景

---

## 目录

1. [快速验证](#1-快速验证)
2. [构建 RAG 知识库](#2-构建-rag-知识库)
3. [知识库问答](#3-知识库问答)
4. [AI 文档整理](#4-ai-文档整理)
5. [内容批量生成](#5-内容批量生成)
6. [Prompt 对比测评](#6-prompt-对比测评)
7. [交互式对话](#7-交互式对话)

---

## 1. 快速验证

```bash
# 查看配置状态 (API Key 脱敏显示)
python main.py check

# 输出示例:
# =======================================================
#    Multi-Model RAG Assistant - Configuration Diagnosis
# =======================================================
#   Default Provider : deepseek
#   Default Model    : deepseek-chat
#   ...
#   [OK] Configured     | deepseek   | sk-abc1...yz123
#   [--] Not Configured | openai     | (未配置)
```

```bash
# 查看所有支持的模型
python main.py models

# 运行完整演示 (需要 API Key)
python main.py demo
```

---

## 2. 构建 RAG 知识库

### 2.1 准备文档

将文档放入 `data/knowledge_base/` 目录，支持格式:

| 格式 | 说明 |
|------|------|
| `.pdf` | PDF 文档 |
| `.txt` | 纯文本 |
| `.docx` | Word 文档 |
| `.md` | Markdown |

```bash
# 示例: 放入测试文档
echo "# 公司考勤制度\n\n## 年假\n入职满1年: 5天\n入职满3年: 10天\n\n## 加班\n工作日: 1.5倍薪资\n周末: 2倍" > data/knowledge_base/policy.txt
```

### 2.2 构建索引

```bash
python main.py build

# 输出:
# [INFO] 发现 1 个文档文件
# [INFO] 加载文档...
# [INFO] 分块完成: 1 -> 3 个块
# [INFO] 构建新索引: 3 个向量
# [INFO] 索引已保存: data/vector_store
# [OK] 知识库就绪! 文档: 1 页, 块: 3, 向量: 3

# 如果后续添加了新文档, 重新构建
python main.py build --force-rebuild
```

---

## 3. 知识库问答

```bash
python main.py ask "公司年假有多少天？"

# 输出:
# ──────────────────────────────────────────────────
# 🤖 回答:
#
# 根据公司考勤制度 [来源: policy.txt]:
#
# - 入职满 1 年: 5 天年假
# - 入职满 3 年: 10 天年假
# ──────────────────────────────────────────────────
```

### 指定模型和 Provider

```bash
# 用 OpenAI 模型
python main.py ask "年假政策" --provider openai --model gpt-4o-mini

# 用智谱 GLM
python main.py ask "年假政策" --provider zhipu --model glm-4-flash
```

### 查看检索详情

```bash
python main.py ask "年假政策" -v
# -v 会显示检索到了哪些文档块
```

---

## 4. AI 文档整理

### 4.1 杂乱文本整理

```bash
python main.py organize "张三 2024年1月入职 负责前端开发 月薪15K 电话13800138000 每周三远程办公"
```

### 4.2 从文件整理

```bash
python main.py organize --file messy_notes.txt
```

输出为结构化 Markdown，自动识别标题层级、列表、表格。

### 4.3 邮件整理 (Python 调用)

```python
from core.business_service import DocumentOrganizer

org = DocumentOrganizer()
resp = org.organize_email("""
From: hr@company.com
To: all@company.com
Subject: 国庆放假通知

各位同事，国庆节10.1-10.7放假。9.28补班。
""")
print(resp.content)  # 结构化邮件概要
```

---

## 5. 内容批量生成

### 5.1 运营文案

```bash
python main.py gen-op "AI办公助手产品发布，主打智能文档整理功能" \
  --platform 公众号 \
  --style 专业
```

### 5.2 招聘 JD

```bash
python main.py gen-jd "招Python后端开发，熟悉FastAPI和LangChain，2年以上经验"
```

### 5.3 商务邮件

```bash
python main.py gen-email "邀请候选人张三参加二面" --email-type 会议邀约
```

### 5.4 批量生成 (Python 调用)

```python
from core.business_service import ContentGenerator

gen = ContentGenerator()
results = gen.batch_generate(
    items=[
        {"requirement": "产品A小红书文案", "platform": "小红书", "style": "活泼"},
        {"requirement": "产品A公众号推文", "platform": "公众号", "style": "专业"},
    ],
    content_type="operation"
)
for r in results:
    print(r.content[:200])
```

---

## 6. Prompt 对比测评

```bash
python tests/test_prompt_compare.py
```

这个脚本会:
1. 用不同 Prompt 模板回答同一问题
2. LLM 作为评判者对各输出打分
3. 输出对比排名和最优 Prompt

---

## 7. 交互式对话

```bash
python main.py chat

# 如果已构建知识库 → RAG 模式 (自动检索)
# 如果未构建 → 纯 LLM 模式
#
# 💬 你: 公司加班费怎么算?
# 🤖 助手: 根据公司考勤制度...
#
# 💬 你: exit
# 👋 再见!
```

---

## 高级用法

### 切换 Embedding Provider

```env
# .env
EMBEDDING_PROVIDER=zhipu
EMBEDDING_MODEL=embedding-2
```

### 调整检索精度

```env
# .env - 提高阈值 = 更精准但可能减少结果
SIMILARITY_THRESHOLD=0.7
# 增加返回数量
RETRIEVAL_K=8
```

### 调整分块策略

```env
# .env - 小块更精准、大块更完整
CHUNK_SIZE=500       # 小块, 适合 FAQ 类
CHUNK_OVERLAP=50
```

---

[← Back to README](../README.md)
