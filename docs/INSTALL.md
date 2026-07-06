# Installation Guide / 安装教程

> 适用于 Windows / macOS / Linux · Python 3.10+

---

## 1. 环境准备

### 检查 Python 版本

```bash
python --version
# 需要 >= 3.10
```

### 克隆项目

```bash
git clone https://github.com/YOUR_USERNAME/multi-model-rag-assistant.git
cd multi-model-rag-assistant
```

---

## 2. 虚拟环境 (推荐)

```bash
# 创建虚拟环境
python -m venv venv

# 激活 (Windows PowerShell)
venv\Scripts\Activate.ps1
# 激活 (Windows CMD)
venv\Scripts\activate.bat
# 激活 (macOS / Linux)
source venv/bin/activate
```

---

## 3. 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖说明:

| 包 | 版本 | 用途 |
|----|------|------|
| `langchain` | >=0.3.20 | RAG 框架 |
| `langchain-openai` | >=0.3.8 | OpenAI SDK 集成 |
| `faiss-cpu` | >=1.9.0 | 本地向量检索 |
| `openai` | >=1.60.0 | 多模型统一 SDK |
| `pypdf` | >=5.0.0 | PDF 解析 |
| `python-docx` | >=1.1.2 | DOCX 解析 |
| `rich` | >=13.9.0 | 终端美化 |
| `tenacity` | >=9.0.0 | 指数退避重试 |
| `tiktoken` | >=0.8.0 | Token 计数 |

---

## 4. 配置 API Key

```bash
# 复制配置模板
cp .env.example .env      # macOS / Linux
copy .env.example .env    # Windows CMD
```

编辑 `.env`，至少填入一个平台的 Key:

```env
# 示例: 使用 DeepSeek (推荐, 国内可直接注册)
DEFAULT_PROVIDER=deepseek
DEFAULT_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-your-actual-deepseek-key

# 如果需要 Embedding
EMBEDDING_PROVIDER=deepseek
EMBEDDING_MODEL=text-embedding-3-small
```

### 获取 API Key

| Provider | 注册地址 | 免费额度 |
|----------|---------|---------|
| DeepSeek | https://platform.deepseek.com | 注册送 500 万 tokens |
| 智谱 GLM | https://open.bigmodel.cn | 注册送额度 |
| 通义千问 | https://dashscope.console.aliyun.com | 有免费额度 |
| OpenAI | https://platform.openai.com | 需充值 |
| 豆包 | https://console.volcengine.com/ark | 有免费额度 |

> **安全提醒**: `.env` 文件已加入 `.gitignore`，不会被提交到 Git。切勿将 API Key 硬编码在代码中。

---

## 5. 验证安装

```bash
# 运行功能自检
python tests/test_all.py
```

预期输出:

```
============================================================
  Multi-Model RAG Assistant - Functional Tests
============================================================
=== 1. Config Module ===
  [PASS] Project root: /path/to/project
  [PASS] Default Provider: deepseek
  ...
=== 6. Utility Modules ===
  [PASS] validate_text_input: ...
  [PASS] UnifiedResponse: ...

============================================================
  Results: 6 passed / 0 failed / 6 total
============================================================
```

---

## 6. 常见问题

<details>
<summary><b>Q: pip install 报错 "Could not find a version..."</b></summary>

确保 Python >= 3.10，尝试: `pip install --upgrade pip`
</details>

<details>
<summary><b>Q: FAISS 安装失败 (macOS ARM)</b></summary>

使用 `faiss-cpu` 而非 `faiss`。如果仍有问题:
```bash
conda install -c conda-forge faiss-cpu
```
</details>

<details>
<summary><b>Q: ImportError: No module named 'dotenv'</b></summary>

可能使用多个 Python，确保用正确的 pip:
```bash
python -m pip install python-dotenv
```
</details>

---

[← Back to README](../README.md)
