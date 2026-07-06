# -*- coding: utf-8 -*-
"""
================================================================================
RAG Knowledge Base Demo Test / RAG 知识库问答案例测试
================================================================================
测试内容:
    1. 自动创建示例知识库文档
    2. 构建 FAISS 索引
    3. 多场景 RAG 问答测试
    4. 验证抗幻觉机制 (问资料中不存在的问题)
    5. 验证来源引用功能

运行: python tests/test_rag_demo.py
================================================================================
"""

import sys
import io
import os
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from utils.formatters import print_status


# ── 示例知识库内容 ────────────────────────────────────────────

SAMPLE_DOCS = {
    "company_policy.txt": """
# 公司考勤与假期管理制度 (2024版)

## 第一章 总则
本公司实行弹性工作制，核心工作时间为 10:00-16:00。
员工每日工作时长不少于 8 小时。

## 第二章 假期类型

### 年假
- 入职满 1 年: 5 天
- 入职满 3 年: 10 年
- 入职满 5 年: 15 天
- 年假须在当年内使用完毕，不可累积至下一年

### 病假
- 每月可请病假 2 天（需提供医院证明）
- 病假期间工资按 80% 发放
- 超过 2 天需提交三甲医院证明

### 事假
- 需提前 3 个工作日申请
- 事假期间无薪资
- 每月事假累计不超过 5 天

## 第三章 加班政策
- 加班需提前报直属上级审批
- 工作日加班按 1.5 倍薪资计算
- 周末加班按 2 倍薪资计算
- 法定节假日加班按 3 倍薪资计算
- 每月加班时长不超过 36 小时

## 第四章 远程办公
- 每周可申请 2 天远程办公
- 远程办公需保持在线（10:00-18:00）
- 紧急会议需 30 分钟内响应
- 远程办公申请需提前 1 天提交

## 第五章 招聘流程
### 技术岗位
1. 简历筛选（HR）
2. 技术笔试（在线编程测试）
3. 技术面试（2 轮：组长 + CTO）
4. HR 面试
5. 终面（VP）

### 非技术岗位
1. 简历筛选
2. HR 初面
3. 部门主管面试
4. 终面（VP）

## 第六章 AI 工具使用规范
- 公司鼓励使用 AI 工具提高工作效率
- 敏感数据（客户信息、财务数据）不得输入外部 AI 平台
- 使用 AI 生成的代码需经过 Code Review
- 禁止将公司内部文档上传至未授权的 AI 服务
- 推荐使用公司内部的 AI 开发平台
""",

    "product_info.txt": """
# SmartOffice AI 产品手册 v2.0

## 产品概述
SmartOffice AI 是一款面向中小企业的智能办公平台，
集成 AI 文档管理、智能日程、自动报告生成等功能。

## 核心功能
1. **AI 文档管理**: 支持 PDF/Word/PPT 自动分类、标签和检索
2. **智能日程**: 基于邮件和聊天记录自动创建日程提醒
3. **自动报告**: 从数据源自动生成周报/月报/季报
4. **知识库**: 企业知识沉淀和智能问答

## 技术架构
- 前端: React 18 + TypeScript + Ant Design
- 后端: Python FastAPI + PostgreSQL + Redis
- AI: LangChain + 开源大模型
- 部署: Docker + Kubernetes

## 定价方案
| 版本 | 价格 | 用户数 | 存储 |
|------|------|--------|------|
| 基础版 | ¥99/月 | 10人 | 10GB |
| 专业版 | ¥299/月 | 50人 | 100GB |
| 企业版 | ¥999/月 | 不限 | 1TB |

## 联系方式
- 官网: https://smartoffice.example.com
- 客服: support@smartoffice.example.com
- 电话: 400-888-9999
""",
}


# ── 测试问答对 ────────────────────────────────────────────────
# (问题, 期望能从知识库中找到答案, 验证维度)

QA_PAIRS = [
    {
        "question": "公司年假有多少天？",
        "expected_source": "company_policy.txt",
        "dimension": "事实提取",
        "description": "测试基础的事实提取能力",
    },
    {
        "question": "加班费怎么计算？",
        "expected_source": "company_policy.txt",
        "dimension": "细节提取",
        "description": "测试多层次信息的提取",
    },
    {
        "question": "技术岗位的面试流程是什么？",
        "expected_source": "company_policy.txt",
        "dimension": "结构化",
        "description": "测试流程/步骤类信息的呈现",
    },
    {
        "question": "SmartOffice 有哪些定价方案？",
        "expected_source": "product_info.txt",
        "dimension": "表格数据",
        "description": "测试表格数据的提取和呈现",
    },
    {
        "question": "公司提供多少天的育儿假？",
        "expected_source": None,  # 文档中不存在
        "dimension": "抗幻觉",
        "description": "测试模型是否诚实地说'不知道'",
    },
    {
        "question": "AI 工具使用有哪些规范？请列出所有规定。",
        "expected_source": "company_policy.txt",
        "dimension": "枚举提取",
        "description": "测试列表类信息的完整提取",
    },
]


def run_rag_demo() -> None:
    """RAG 知识库问答案例演示。"""
    from core.rag_engine import (
        RAGPipeline, DocumentLoader, TextChunker
    )
    from core.model_factory import ModelFactory

    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先在 .env 中配置 API Key")
        return

    print("=" * 65)
    print("  RAG Knowledge Base Demo Test")
    print(f"  Model: {settings.DEFAULT_PROVIDER} / {settings.DEFAULT_MODEL}")
    print("=" * 65)

    # ── Step 1: 准备知识库 ──
    kb_dir = settings.KNOWLEDGE_BASE_DIR
    kb_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Step 1] Creating sample documents...")
    for filename, content in SAMPLE_DOCS.items():
        filepath = kb_dir / filename
        filepath.write_text(content, encoding="utf-8")
        print(f"  Created: {filename} ({len(content)} chars)")

    # ── Step 2: 构建索引 ──
    print("\n[Step 2] Building FAISS index...")
    pipeline = RAGPipeline()
    result = pipeline.build_knowledge_base(force_rebuild=True)
    print(f"  Documents: {result.get('document_count')} pages")
    print(f"  Chunks: {result.get('chunk_count')}")
    print(f"  Vectors: {result.get('index_size')}")

    # ── Step 3: 批量问答测试 ──
    factory = ModelFactory()
    provider = settings.DEFAULT_PROVIDER
    model = settings.DEFAULT_MODEL

    print(f"\n[Step 3] Running Q&A tests ({len(QA_PAIRS)} questions)...")
    print("=" * 65)

    score = 0

    for i, qa in enumerate(QA_PAIRS, 1):
        question = qa["question"]
        dimension = qa["dimension"]
        desc = qa["description"]

        print(f"\n  [{i}/{len(QA_PAIRS)}] [{dimension}] {desc}")
        print(f"  Q: {question}")

        # 检索
        docs = pipeline.search(question, k=3)
        if docs:
            sources = list(set(
                os.path.basename(str(d.metadata.get("source", "?")))
                for d in docs
            ))
            scores = [f"{d.metadata.get('score', 0):.3f}" for d in docs]
            print(f"  Retrieved: {len(docs)} docs, sources={sources}, scores={scores}")
        else:
            print(f"  Retrieved: 0 docs")

        # 生成回答
        resp = pipeline.query(
            question=question,
            llm_provider=provider,
            llm_model=model,
        )

        if resp.success:
            # 截取前 300 字符展示
            preview = resp.content[:300].replace("\n", "\n  ")
            print(f"  A: {preview}...")

            # 自动评分逻辑
            answer_lower = resp.content.lower()

            # 抗幻觉检查
            if qa["expected_source"] is None:
                anti_hallucination_keywords = [
                    "无法", "没有", "不包含", "未提供",
                    "cannot", "not found", "not mentioned",
                    "不存在", "未能找到",
                ]
                if any(kw in answer_lower for kw in anti_hallucination_keywords):
                    print(f"  [PASS] Anti-hallucination: model admitted lack of info")
                    score += 1
                else:
                    print(f"  [WARN] Model may have hallucinated (expected 'not found')")
            else:
                # 来源检查
                if "来源" in resp.content or "source" in answer_lower or "文档" in resp.content:
                    print(f"  [PASS] Source attribution detected")
                    score += 1
                else:
                    print(f"  [NOTE] No explicit source citation")
                    score += 0.5
        else:
            print(f"  [FAIL] {resp.error}")

    # ── 汇总 ──
    print(f"\n{'=' * 65}")
    print(f"  RAG Demo Results: {score}/{len(QA_PAIRS)} passed")
    print(f"{'=' * 65}")

    if score >= len(QA_PAIRS) * 0.8:
        print_status("success", "RAG system working well!")
    elif score >= len(QA_PAIRS) * 0.5:
        print_status("warn", "RAG partially working, check retrieval threshold")
    else:
        print_status("error", "RAG needs debugging")

    # ── Step 4: 展示抗幻觉 ──
    print(f"\n{'─' * 65}")
    print("  Anti-Hallucination Showcase")
    print(f"{'─' * 65}")

    hallucination_test_questions = [
        "公司股票期权怎么分配？",         # 不在知识库
        "SmartOffice 的退款政策是什么？",  # 不在知识库
    ]
    for q in hallucination_test_questions:
        print(f"\n  Q: {q}")
        resp = pipeline.query(question=q, llm_provider=provider, llm_model=model)
        if resp.success:
            print(f"  A: {resp.content[:200]}...")

    print_status("success", "RAG demo completed!")
    print()


if __name__ == "__main__":
    run_rag_demo()
