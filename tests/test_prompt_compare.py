# -*- coding: utf-8 -*-
"""
================================================================================
Prompt Engineering Comparison Test / Prompt 工程效果对比测试
================================================================================
测试内容:
    1. 用同一任务测试多个 Prompt 模板
    2. LLM-as-Judge 三 维评分 (清晰度/完整性/可用性)
    3. 输出对比排名
    4. 展示优化前后效果差异

运行: python tests/test_prompt_compare.py
================================================================================
"""

import sys
import io
import json
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from utils.formatters import print_status, print_table


# ── 测试任务 ──────────────────────────────────────────────────

TEST_TASK = """
请基于以下内容，整理一份结构化的员工入职指南。

张三，2024年1月15日入职，技术部前端开发工程师，月薪15000元，
试用期3个月，试用期薪资80%。上班时间9:00-18:00，弹性1小时。
公司提供五险一金，额外有补充商业保险。年假入职满1年5天。
每周三可远程办公。办公地点在北京海淀区中关村。
直属上级是前端组长李四。电脑由公司统一配发MacBook Pro。
入职需要带身份证、学历证、银行卡。"""


# ── 对比 Prompt ──────────────────────────────────────────────

PROMPT_A = """你是一个文档整理助手。请把输入内容整理一下。"""

PROMPT_B = """你是一个专业的文档整理专家。请将输入内容整理成 Markdown 格式，使用标题、列表等。"""

PROMPT_C = """你是一个资深办公文档整理专家。你的任务是将杂乱的非结构化文本整理为规范、清晰的 Markdown 文档。

【整理规则】
1. 使用 # ## ### 建立清晰的标题层级
2. 关键信息（日期、金额、人名）用 **粗体** 标注
3. 适合对比的信息用 Markdown 表格呈现
4. 事项列表用 - 或 1. 的有序/无序列表
5. 每个段落聚焦一个主题

【输出要求】
- 直接输出 Markdown，不要加解释
- 不要添加原文中没有的信息"""

# ── 评分 Prompt ──────────────────────────────────────────────

JUDGE_PROMPT = """你是一个 Prompt 工程评审专家。请根据以下标准对 AI 的输出进行评分。

【评分标准】(每项 0-10 分)

1. **清晰度 (clarity)**: 输出结构是否清晰？标题层级是否合理？信息是否易于查找？
2. **完整性 (completeness)**: 是否完整覆盖了原文的所有信息点？有没有遗漏？
3. **可用性 (usability)**: 输出是否可以直接使用？是否需要人工二次编辑？

【测试任务】
{task}

【AI 输出结果 (使用 Prompt: {prompt_name})】
{output}

请返回 JSON (只返回 JSON):
{{"clarity": <0-10>, "completeness": <0-10>, "usability": <0-10>, "notes": "<评语>"}}"""


def run_compare() -> None:
    """对比不同 Prompt 的效果。"""
    from core.model_factory import ModelFactory

    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先在 .env 中配置 API Key")
        return

    factory = ModelFactory()
    provider = settings.DEFAULT_PROVIDER
    model = settings.DEFAULT_MODEL

    prompts = [
        ("Prompt_A (基线)", PROMPT_A),
        ("Prompt_B (改进)", PROMPT_B),
        ("Prompt_C (优化)", PROMPT_C),
    ]

    print("=" * 65)
    print("  Prompt Engineering Comparison Test")
    print(f"  Model: {provider} / {model}")
    print("=" * 65)

    results = []

    for name, system_prompt in prompts:
        print(f"\n{'─' * 65}")
        print(f"  Testing: {name}")
        print(f"  Prompt: {system_prompt[:80]}...")
        print(f"{'─' * 65}")

        # 生成输出
        resp = factory.invoke(
            prompt=TEST_TASK.strip(),
            system_prompt=system_prompt,
            provider=provider,
            model=model,
            temperature=0.1,
        )

        if not resp.success:
            print(f"  [FAIL] {resp.error}")
            results.append({"name": name, "success": False, "error": resp.error})
            continue

        print(f"  Output ({len(resp.content)} chars):")
        # 打印前 300 字符
        preview = resp.content[:300].replace("\n", "\n  ")
        print(f"  {preview}...")

        # LLM 评分
        judge_input = JUDGE_PROMPT.format(
            task=TEST_TASK[:500],
            prompt_name=name,
            output=resp.content[:2500],
        )

        judge_resp = factory.invoke(
            prompt=judge_input,
            system_prompt="你是一个专业的 Prompt 工程评审专家。只返回 JSON。",
            temperature=0.1,
            max_tokens=400,
        )

        scores = {}
        if judge_resp.success:
            content = judge_resp.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            try:
                scores = json.loads(content)
            except json.JSONDecodeError:
                try:
                    # Try to extract just the JSON object
                    import re
                    match = re.search(r'\{[^}]+\}', content)
                    if match:
                        scores = json.loads(match.group())
                except:
                    pass

        total = (
            scores.get("clarity", 0) * 0.3
            + scores.get("completeness", 0) * 0.3
            + scores.get("usability", 0) * 0.4
        )

        results.append({
            "name": name,
            "success": True,
            "output_len": len(resp.content),
            "clarity": scores.get("clarity", 0),
            "completeness": scores.get("completeness", 0),
            "usability": scores.get("usability", 0),
            "total": round(total, 1),
            "notes": scores.get("notes", ""),
        })

        print(f"  Score: clarity={scores.get('clarity','?')}, "
              f"completeness={scores.get('completeness','?')}, "
              f"usability={scores.get('usability','?')} → "
              f"Total: {total:.1f}/10")

    # ── 汇总报告 ──
    print(f"\n\n{'=' * 65}")
    print("  PROMPT COMPARISON REPORT")
    print(f"{'=' * 65}\n")

    rows = []
    ranked = sorted(
        [r for r in results if r.get("success")],
        key=lambda r: r.get("total", 0),
        reverse=True,
    )
    for i, r in enumerate(ranked):
        medal = ["[1st]", "[2nd]", "[3rd]"][i] if i < 3 else f"[{i+1}th]"
        rows.append([
            f"{medal} {r['name']}",
            str(r.get("clarity", "?")),
            str(r.get("completeness", "?")),
            str(r.get("usability", "?")),
            f"{r.get('total', 0):.1f}/10",
            r.get("notes", "")[:40],
        ])

    print_table(
        "Prompt Comparison Results",
        ["Prompt", "Clarity", "Completeness", "Usability", "Total", "Notes"],
        rows,
    )

    # 结论
    if ranked:
        best = ranked[0]
        print(f"\n  Conclusion: {best['name']} 表现最优 (Score: {best['total']}/10)")
        print(f"  Key Insight: 详细的 Prompt 工程 (角色设定 + 规则约束 + 格式要求)")
        print(f"  能够显著提升 LLM 的输出质量。")
    print()


if __name__ == "__main__":
    run_compare()
