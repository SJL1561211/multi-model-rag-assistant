# -*- coding: utf-8 -*-
"""
================================================================================
Multi-Model Performance Comparison Test / 多模型效果对比测试
================================================================================
测试内容:
    1. 同一问题发送给不同模型
    2. 对比响应速度 (Latency)
    3. 对比 Token 消耗
    4. 对比回答质量 (LLM-as-Judge)
    5. 生成对比报告

运行: python tests/test_model_compare.py

注意: 需要至少配置 2 个 provider 的 API Key 才能完整运行
================================================================================
"""

import sys
import io
import os
import time
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from utils.formatters import print_status, print_table, UnifiedResponse


# ── 测试问题集 ────────────────────────────────────────────────
# 覆盖: 推理 / 创意 / 知识 / 代码 / 翻译

TEST_QUESTIONS = [
    {
        "id": "logic",
        "category": "逻辑推理",
        "question": "小明比小红大3岁，5年后小明20岁，请问小红现在几岁？一步步推理。",
        "expected_traits": "需要逻辑推理能力",
    },
    {
        "id": "creative",
        "category": "创意写作",
        "question": "用200字写一个关于AI改变办公方式的微型故事，要有画面感。",
        "expected_traits": "需要创意和叙事能力",
    },
    {
        "id": "knowledge",
        "category": "知识问答",
        "question": "请用表格对比 REST API 和 GraphQL 的优缺点。",
        "expected_traits": "需要知识储备和结构化输出能力",
    },
    {
        "id": "code",
        "category": "代码生成",
        "question": "用Python写一个函数，将字典列表转为Markdown表格字符串。",
        "expected_traits": "需要代码生成能力",
    },
    {
        "id": "translate",
        "category": "翻译",
        "question": "将以下句子翻译为英文：'大模型正在改变我们与信息交互的方式，RAG技术让AI能够基于私有知识给出更精准的回答。'",
        "expected_traits": "需要翻译能力",
    },
]

# ── 对比评分 Prompt ──────────────────────────────────────────

JUDGE_PROMPT = """你是一个 LLM 输出质量评估专家。请对以下回答进行评分。

【评分标准】(每项 0-10 分)
1. 准确性 (accuracy): 回答是否正确、无事实错误
2. 完整性 (completeness): 是否完整回应了问题
3. 清晰度 (clarity): 结构是否清晰、易于理解
4. 简洁性 (conciseness): 是否言简意赅、无冗余
5. 格式 (formatting): 排版是否美观

【原始问题】
{question}

【待评估回答】
{answer}

请返回 JSON:
```json
{{"accuracy": <0-10>, "completeness": <0-10>, "clarity": <0-10>, "conciseness": <0-10>, "formatting": <0-10>, "overall": <0-10>, "comment": "<简短评语>"}}
```"""


import json


def judge_answer(question: str, answer: str, factory) -> dict:
    """用 LLM 评判回答质量."""
    prompt = JUDGE_PROMPT.format(question=question, answer=answer[:2000])
    try:
        resp = factory.invoke(
            prompt=prompt,
            system_prompt="你是一个专业的 AI 输出质量评估专家。",
            temperature=0.1,
            max_tokens=500,
        )
        if resp.success:
            content = resp.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            return json.loads(content)
    except Exception as e:
        print(f"  [WARN] Judge failed: {e}")
    return {"overall": 0, "comment": "Evaluation failed"}


def run_compare() -> None:
    """主流程: 多模型对比测试。"""
    from core.model_factory import ModelFactory

    settings = get_settings()
    factory = ModelFactory()

    # 找出所有已配置的 provider
    configured = settings.list_configured_providers()
    if len(configured) < 2:
        print_status("warn", f"只有 {len(configured)} 个 provider 已配置, 对比效果有限")
        print_status("info", "建议在 .env 中配置至少 2 个 provider 的 API Key")
        if not configured:
            print_status("error", "没有可用的 provider, 请先配置 API Key")
            return

    print("=" * 70)
    print("  Multi-Model Performance Comparison Test")
    print(f"  Providers: {configured}")
    print("=" * 70)

    # 结果汇总
    all_results = {provider: [] for provider in configured}

    for provider in configured:
        model = settings.get_default_model(provider)  # type: ignore[arg-type]
        print(f"\n{'─' * 70}")
        print(f"  Testing: {provider} / {model}")
        print(f"{'─' * 70}")

        for tq in TEST_QUESTIONS:
            qid = tq["id"]
            cat = tq["category"]
            question = tq["question"]
            print(f"\n  [{cat}] {question[:50]}...")

            # 计时
            t0 = time.perf_counter()
            resp = factory.invoke(
                prompt=question,
                provider=provider,  # type: ignore[arg-type]
                model=model,
                temperature=0.1,
                max_tokens=500,
            )
            latency = (time.perf_counter() - t0) * 1000

            if resp.success:
                # 质量评估
                scores = judge_answer(question, resp.content, factory)
                all_results[provider].append({
                    "question_id": qid,
                    "category": cat,
                    "latency_ms": latency,
                    "tokens": resp.tokens_used,
                    "scores": scores,
                })
                print(f"    Latency: {latency:.0f}ms | Tokens: {resp.tokens_used} | "
                      f"Score: {scores.get('overall', '?')}/10")
            else:
                print(f"    [FAIL] {resp.error[:80]}")
                all_results[provider].append({
                    "question_id": qid,
                    "category": cat,
                    "latency_ms": latency,
                    "tokens": 0,
                    "scores": {"overall": 0, "comment": resp.error},
                })

    # ── 汇总报告 ──
    print(f"\n\n{'=' * 70}")
    print("  COMPARISON REPORT")
    print(f"{'=' * 70}\n")

    # 按维度统计
    report_rows = []
    for provider in configured:
        results = all_results[provider]
        if not results:
            continue
        avg_latency = sum(r["latency_ms"] for r in results) / len(results)
        avg_tokens = sum(r["tokens"] for r in results) / len(results)
        avg_score = sum(r["scores"].get("overall", 0) for r in results) / len(results)
        report_rows.append([
            provider,
            f"{avg_latency:.0f}ms",
            f"{avg_tokens:.0f}",
            f"{avg_score:.1f}/10",
            f"{len([r for r in results if r['tokens'] > 0])}/{len(results)}",
        ])

    print_table(
        "Model Comparison Summary",
        ["Provider", "Avg Latency", "Avg Tokens", "Avg Score", "Success Rate"],
        report_rows,
    )

    # 按类别对比
    print("\n  Score by Category:")
    categories = [tq["category"] for tq in TEST_QUESTIONS]
    for cat in categories:
        row = [cat]
        for provider in configured:
            cat_results = [r for r in all_results[provider] if r["category"] == cat]
            if cat_results:
                avg = sum(r["scores"].get("overall", 0) for r in cat_results) / len(cat_results)
                row.append(f"{avg:.1f}")
            else:
                row.append("N/A")
        print(f"    {' | '.join(row)}")

    # 最优推荐
    print(f"\n{'─' * 70}")
    print("  Recommendation:")
    best_provider = max(
        configured,
        key=lambda p: sum(r["scores"].get("overall", 0) for r in all_results[p])
        / max(len(all_results[p]), 1)
    )
    best_results = all_results[best_provider]
    avg_score = sum(r["scores"].get("overall", 0) for r in best_results) / len(best_results)
    avg_latency = sum(r["latency_ms"] for r in best_results) / len(best_results)
    print(f"  Best Overall: {best_provider} (Score: {avg_score:.1f}/10, Latency: {avg_latency:.0f}ms)")
    print(f"{'─' * 70}\n")


if __name__ == "__main__":
    run_compare()
