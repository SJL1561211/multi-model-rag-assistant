"""
================================================================================
模块2: 精细化 Prompt 工程系统 (Prompt Engineering System)
================================================================================
功能:
    - 内置 5 大场景 Prompt 模板库 (办公 / 文档 / 招聘 / 内容生成 / 通用)
    - Prompt 效果自动打分 (清晰度 / 完整性 / 可用性 三 维评估)
    - 多 Prompt 对比测评 (A/B Test)
    - Prompt 自动迭代优化 (基于评分反馈)

适用场景:
    1. 办公文档整理:  杂乱文本 → 结构化 Markdown
    2. 文档信息提取:  合同/政策 → 关键条款
    3. 招聘智能问答:  JD + 简历 → 匹配分析
    4. 内容批量生成:  运营文案 / 招聘文案 / 邮件
    5. 通用 RAG 问答:  基于知识库的精确问答

设计模式:
    - 模板方法: BasePromptTemplate → 具体场景模板
    - 策略模式: 不同评分策略可插拔
    - 观察者模式: 优化过程的回调通知

面试要点:
    - Prompt 四层结构: 角色 → 能力 → 格式 → 边界
    - 评分体系设计: 多维度 + 定量 + 可复制
    - 迭代优化: 基于反馈的自动化调优闭环
================================================================================
"""

import json
import logging
import time
from typing import Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum

from utils.formatters import UnifiedResponse, print_status

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 场景枚举
# ═══════════════════════════════════════════════════════════════

class Scenario(str, Enum):
    """Prompt 应用场景枚举。"""
    OFFICE_DOC     = "office"       # 办公文档整理
    DOC_EXTRACT    = "doc_extract"  # 文档信息提取
    RECRUITMENT    = "recruitment"  # 招聘智能问答
    CONTENT_GEN    = "content_gen"  # 内容批量生成
    RAG_DEFAULT    = "rag_default"  # 通用 RAG 问答
    TECH_ANALYSIS  = "tech_analysis" # 技术文档分析


# ═══════════════════════════════════════════════════════════════
# Prompt 模板数据结构
# ═══════════════════════════════════════════════════════════════

@dataclass
class PromptTemplate:
    """
    单个 Prompt 模板。

    Attributes:
        name:          模板名称 (唯一标识)
        scenario:      适用场景
        system_prompt: 系统角色设定
        user_template: 用户输入模板 (支持 {variable} 占位)
        description:   模板描述
        version:       版本号
    """
    name: str
    scenario: Scenario
    system_prompt: str
    user_template: str = "{input}"
    description: str = ""
    version: str = "1.0"

    def format(self, **kwargs: Any) -> tuple[str, str]:
        """
        填充模板变量，返回 (system_prompt, user_prompt)。

        Args:
            **kwargs: 模板变量，至少包含 'input'

        Returns:
            (system_prompt, user_prompt) 元组
        """
        user_prompt = self.user_template.format(**kwargs)
        return self.system_prompt, user_prompt


# ═══════════════════════════════════════════════════════════════
# Prompt 模板库
# ═══════════════════════════════════════════════════════════════

class PromptLibrary:
    """
    Prompt 模板注册中心 — 5 大场景内置模板。

    使用方式:
        >>> lib = PromptLibrary()
        >>> tmpl = lib.get(Scenario.OFFICE_DOC)
        >>> system, user = tmpl.format(input="一段杂乱文本")
    """

    def __init__(self) -> None:
        self._templates: dict[str, PromptTemplate] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        """注册所有内置 Prompt 模板。"""
        defaults = _BUILTIN_PROMPTS
        for tmpl in defaults:
            self.register(tmpl)

    def register(self, template: PromptTemplate) -> None:
        """注册一个 Prompt 模板。"""
        self._templates[template.name] = template
        logger.debug(f"Prompt 模板已注册: {template.name} (v{template.version})")

    def get(self, name: str | Scenario) -> PromptTemplate:
        """
        获取 Prompt 模板。

        Args:
            name: 模板名称 或 Scenario 枚举值

        Returns:
            PromptTemplate 实例

        Raises:
            KeyError: 模板不存在
        """
        key = name.value if isinstance(name, Scenario) else name
        if key not in self._templates:
            available = list(self._templates.keys())
            raise KeyError(
                f"模板 '{key}' 不存在。可选: {available}"
            )
        return self._templates[key]

    def list_by_scenario(self, scenario: Scenario) -> list[PromptTemplate]:
        """列出某个场景下的所有模板。"""
        return [
            t for t in self._templates.values()
            if t.scenario == scenario
        ]

    def list_all(self) -> list[str]:
        """列出所有模板名称。"""
        return list(self._templates.keys())

    def __len__(self) -> int:
        return len(self._templates)


# ═══════════════════════════════════════════════════════════════
# Prompt 评分系统
# ═══════════════════════════════════════════════════════════════

@dataclass
class PromptScore:
    """
    Prompt 效果评分。

    三个维度 (每项 0-10 分):
        - clarity:    清晰度 — 输出结构是否清晰
        - completeness: 完整性 — 是否覆盖所有需求
        - usability:  可用性 — 结果是否可直接使用
    """
    template_name: str
    clarity: float = 0.0
    completeness: float = 0.0
    usability: float = 0.0
    notes: str = ""
    raw_output: str = ""

    @property
    def total(self) -> float:
        """综合得分 (加权平均)。"""
        return round(
            self.clarity * 0.3 +
            self.completeness * 0.3 +
            self.usability * 0.4,
            2,
        )

    @property
    def grade(self) -> str:
        """等级划分。"""
        s = self.total
        if s >= 9.0: return "A+ (优秀)"
        if s >= 8.0: return "A  (良好)"
        if s >= 7.0: return "B  (合格)"
        if s >= 6.0: return "C  (一般)"
        return "D  (需改进)"

    def to_dict(self) -> dict:
        return {
            "template_name": self.template_name,
            "clarity": self.clarity,
            "completeness": self.completeness,
            "usability": self.usability,
            "total": self.total,
            "grade": self.grade,
            "notes": self.notes,
        }


class PromptScorer:
    """
    Prompt 效果评分器。

    使用 LLM 作为评判者，对 Prompt 输出进行三维评分。
    这样可以自动化地评估不同 Prompt 的质量。

    使用方式:
        >>> scorer = PromptScorer(factory)
        >>> score = scorer.evaluate("template_name", llm_output, task_description)
        >>> print(f"总分: {score.total}, 等级: {score.grade}")
    """

    # 评分用的 Meta-Prompt
    SCORING_PROMPT = """你是一个 Prompt 工程评审专家。请根据以下标准对 AI 的输出结果进行评分。

【评分标准】(每项 0-10 分)
1. 清晰度 (clarity): 输出结构是否清晰？是否易于阅读和理解？
2. 完整性 (completeness): 是否完整覆盖了任务需求？是否有遗漏？
3. 可用性 (usability): 结果是否可以直接使用？是否需要人工二次加工？

【原始任务描述】
{task_description}

【AI 输出结果】
{output}

请以 JSON 格式返回评分结果:
```json
{{
    "clarity": <0-10>,
    "completeness": <0-10>,
    "usability": <0-10>,
    "notes": "<简短评语>"
}}
```

只返回 JSON，不要其他内容。"""

    def __init__(self, model_factory=None) -> None:
        """
        Args:
            model_factory: ModelFactory 实例，用于调用 LLM 进行评分
        """
        self._factory = model_factory  # 延迟导入避免循环依赖

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    def evaluate(
        self,
        template_name: str,
        llm_output: str,
        task_description: str = "通用问答任务",
    ) -> PromptScore:
        """
        对 LLM 输出进行评分。

        Args:
            template_name:   被评分的模板名称
            llm_output:      LLM 的实际输出
            task_description: 任务描述

        Returns:
            PromptScore 评分结果
        """
        factory = self._get_factory()
        scoring_input = self.SCORING_PROMPT.format(
            task_description=task_description,
            output=llm_output[:3000],  # 截断过长输出
        )

        try:
            resp = factory.invoke(
                prompt=scoring_input,
                system_prompt="你是一个专业的 Prompt 工程评审专家。",
                temperature=0.1,
                max_tokens=500,
            )

            if resp.success:
                # 解析 JSON (提取 ```json ... ``` 中的内容)
                content = resp.content.strip()
                # 尝试提取 JSON
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]

                data = json.loads(content)
                return PromptScore(
                    template_name=template_name,
                    clarity=float(data.get("clarity", 5)),
                    completeness=float(data.get("completeness", 5)),
                    usability=float(data.get("usability", 5)),
                    notes=data.get("notes", ""),
                    raw_output=llm_output,
                )
            else:
                return PromptScore(
                    template_name=template_name,
                    notes=f"评分 LLM 调用失败: {resp.error}",
                )

        except Exception as e:
            logger.warning(f"Prompt 评分失败: {e}")
            return PromptScore(
                template_name=template_name,
                notes=f"评分异常: {str(e)}",
            )


# ═══════════════════════════════════════════════════════════════
# Prompt 对比测评
# ═══════════════════════════════════════════════════════════════

@dataclass
class CompareResult:
    """多 Prompt 对比结果。"""
    task: str
    scores: list[PromptScore]
    winner: str = ""
    analysis: str = ""

    @property
    def ranked(self) -> list[PromptScore]:
        """按总分降序排列。"""
        return sorted(self.scores, key=lambda s: s.total, reverse=True)

    def report(self) -> str:
        """生成对比报告。"""
        lines = [
            f"═══ Prompt 对比报告 ═══",
            f"任务: {self.task}",
            f"参赛模板: {len(self.scores)} 个",
            "",
        ]
        for i, s in enumerate(self.ranked, start=1):
            crown = "👑" if i == 1 else f"  {i}."
            lines.append(
                f"{crown} {s.template_name:30s}  "
                f"总分: {s.total:.1f}  [{s.grade}]  "
                f"(清晰:{s.clarity:.1f} 完整:{s.completeness:.1f} 可用:{s.usability:.1f})"
            )
            if s.notes:
                lines.append(f"   评语: {s.notes}")

        if self.analysis:
            lines.append(f"\n📊 分析:\n{self.analysis}")

        return "\n".join(lines)


class PromptComparator:
    """
    Prompt 对比测评器 — A/B Test 多个 Prompt 模板。

    使用方式:
        >>> comparator = PromptComparator(factory, scorer)
        >>> result = comparator.compare(
        ...     template_names=["office_v1", "office_v2"],
        ...     test_input="一段测试文本",
        ...     task_description="文档整理",
        ... )
        >>> print(result.report())
    """

    def __init__(self, model_factory=None, scorer: Optional[PromptScorer] = None) -> None:
        self._factory = model_factory
        self.scorer = scorer or PromptScorer(model_factory)
        self.library = PromptLibrary()

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    def compare(
        self,
        template_names: list[str],
        test_input: str,
        task_description: str = "通用问答",
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> CompareResult:
        """
        对多个 Prompt 模板进行对比测评。

        Args:
            template_names:   待对比的模板名列表
            test_input:       统一的测试输入
            task_description: 任务描述
            provider:         LLM provider
            model:            LLM model

        Returns:
            CompareResult 对比结果
        """
        factory = self._get_factory()
        scores: list[PromptScore] = []

        print_status("info", f"开始 Prompt 对比: {len(template_names)} 个模板")

        for tmpl_name in template_names:
            try:
                tmpl = self.library.get(tmpl_name)
            except KeyError:
                logger.warning(f"模板不存在: {tmpl_name}, 跳过")
                continue

            print_status("info", f"  测试: {tmpl_name} (v{tmpl.version})")

            # 用该模板调用 LLM
            system, user = tmpl.format(input=test_input)
            resp = factory.invoke(
                prompt=user,
                system_prompt=system,
                provider=provider,
                model=model,
                temperature=0.1,
            )

            if resp.success:
                # 对输出进行评分
                score = self.scorer.evaluate(
                    template_name=tmpl_name,
                    llm_output=resp.content,
                    task_description=task_description,
                )
                scores.append(score)
            else:
                scores.append(PromptScore(
                    template_name=tmpl_name,
                    notes=f"LLM 调用失败: {resp.error}",
                ))

        # 确定 winner
        winner = ""
        if scores:
            ranked = sorted(scores, key=lambda s: s.total, reverse=True)
            winner = ranked[0].template_name

        result = CompareResult(
            task=task_description,
            scores=scores,
            winner=winner,
            analysis=f"共评测 {len(scores)} 个模板，最优: {winner}",
        )

        print_status("success", f"对比完成! 最优模板: {winner}")
        return result


# ═══════════════════════════════════════════════════════════════
# Prompt 自动迭代优化
# ═══════════════════════════════════════════════════════════════

class PromptOptimizer:
    """
    Prompt 自动迭代优化器。

    原理:
        1. 用当前 Prompt 生成输出
        2. 对输出进行评分
        3. 如果评分低于阈值，让 LLM 分析问题并改进 Prompt
        4. 重复直到评分达标或达到最大迭代次数

    使用方式:
        >>> optimizer = PromptOptimizer(factory, scorer)
        >>> improved = optimizer.optimize(
        ...     template_name="office_v1",
        ...     test_input="测试文本",
        ...     target_score=8.0,
        ...     max_iterations=3,
        ... )
    """

    OPTIMIZER_PROMPT = """你是一个 Prompt 工程优化专家。请分析以下 Prompt 的输出问题，并给出改进后的 System Prompt。

【当前 Prompt】
{current_prompt}

【测试输入】
{test_input}

【LLM 实际输出】
{llm_output}

【输出评分】
- 清晰度: {clarity}/10
- 完整性: {completeness}/10
- 可用性: {usability}/10

【存在的问题】
{issues}

请输出改进后的 System Prompt（只输出 Prompt 内容，不要解释）:
```prompt
<改进后的 System Prompt>
```"""

    def __init__(
        self,
        model_factory=None,
        scorer: Optional[PromptScorer] = None,
    ) -> None:
        self._factory = model_factory
        self.scorer = scorer or PromptScorer(model_factory)
        self.library = PromptLibrary()

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    def optimize(
        self,
        template_name: str,
        test_input: str,
        target_score: float = 8.0,
        max_iterations: int = 3,
        provider: Optional[str] = None,
        callback: Optional[Callable[[int, PromptScore, str], None]] = None,
    ) -> PromptTemplate:
        """
        迭代优化 Prompt 模板。

        Args:
            template_name:  待优化的模板名
            test_input:     测试输入
            target_score:   目标分数 (0-10)
            max_iterations: 最大迭代次数
            provider:       LLM provider
            callback:       每次迭代后的回调 (iteration, score, improved_prompt)

        Returns:
            优化后的 PromptTemplate
        """
        factory = self._get_factory()
        current_tmpl = self.library.get(template_name)

        print_status("info", f"开始优化 Prompt: {template_name} (目标分数: {target_score})")

        for iteration in range(1, max_iterations + 1):
            print_status("info", f"  迭代 {iteration}/{max_iterations}...")

            # Step 1: 用当前 Prompt 生成输出
            system, user = current_tmpl.format(input=test_input)
            resp = factory.invoke(
                prompt=user,
                system_prompt=system,
                provider=provider,
                temperature=0.1,
            )

            if not resp.success:
                logger.warning(f"迭代 {iteration}: LLM 调用失败, 停止优化")
                break

            # Step 2: 评分
            score = self.scorer.evaluate(
                template_name=current_tmpl.name,
                llm_output=resp.content,
                task_description=current_tmpl.description,
            )

            print_status(
                "success" if score.total >= target_score else "warn",
                f"  评分: {score.total:.1f}/10 [{score.grade}]",
            )

            if score.total >= target_score:
                print_status("success", f"  已达到目标分数! 停止迭代")
                break

            # Step 3: 分析问题并改进 Prompt
            if iteration < max_iterations:
                issues = self._identify_issues(score)
                improved_prompt = self._generate_improved_prompt(
                    current_prompt=current_tmpl.system_prompt,
                    test_input=test_input,
                    llm_output=resp.content,
                    score=score,
                    issues=issues,
                    provider=provider,
                )

                if improved_prompt and improved_prompt != current_tmpl.system_prompt:
                    current_tmpl = PromptTemplate(
                        name=f"{template_name}_v{iteration + 1}",
                        scenario=current_tmpl.scenario,
                        system_prompt=improved_prompt,
                        user_template=current_tmpl.user_template,
                        description=current_tmpl.description,
                        version=f"{int(current_tmpl.version.split('.')[0]) + 1}.0",
                    )
                    logger.info(f"  生成改进版本: {current_tmpl.name}")
                    if callback:
                        callback(iteration, score, improved_prompt)

        return current_tmpl

    def _identify_issues(self, score: PromptScore) -> str:
        """根据评分识别问题。"""
        issues = []
        if score.clarity < 7:
            issues.append("输出结构不够清晰")
        if score.completeness < 7:
            issues.append("输出内容不够完整")
        if score.usability < 7:
            issues.append("输出结果需要较多人工加工")
        return "; ".join(issues) if issues else "无明显问题"

    def _generate_improved_prompt(
        self,
        current_prompt: str,
        test_input: str,
        llm_output: str,
        score: PromptScore,
        issues: str,
        provider: Optional[str] = None,
    ) -> Optional[str]:
        """让 LLM 生成改进后的 Prompt。"""
        factory = self._get_factory()
        opt_input = self.OPTIMIZER_PROMPT.format(
            current_prompt=current_prompt,
            test_input=test_input,
            llm_output=llm_output[:2000],
            clarity=score.clarity,
            completeness=score.completeness,
            usability=score.usability,
            issues=issues,
        )

        resp = factory.invoke(
            prompt=opt_input,
            system_prompt="你是一个 Prompt 工程优化专家。",
            temperature=0.3,
            max_tokens=1000,
            provider=provider,
        )

        if resp.success:
            content = resp.content.strip()
            # 提取 ```prompt ... ``` 中的内容
            if "```prompt" in content:
                content = content.split("```prompt")[1].split("```")[0]
            elif "```" in content:
                # 尝试提取第一个代码块
                parts = content.split("```")
                if len(parts) >= 3:
                    content = parts[1]
            return content.strip()

        return None


# ═══════════════════════════════════════════════════════════════
# 内置 Prompt 模板定义
# ═══════════════════════════════════════════════════════════════

_BUILTIN_PROMPTS: list[PromptTemplate] = [

    # ── 1. 办公文档整理 ───────────────────────────────────────
    PromptTemplate(
        name="office_doc_organizer",
        scenario=Scenario.OFFICE_DOC,
        system_prompt="""你是一个资深办公文档整理专家。你的任务是将杂乱的非结构化文本整理为规范、清晰的 Markdown 文档。

【整理规则】
1. **层次结构**: 使用 # ## ### 建立清晰的标题层级
2. **关键信息提取**: 日期、金额、人名、地点等信息用 **粗体** 标注
3. **列表使用**: 事项、步骤、规则使用 - 或 1. 的有序/无序列表
4. **表格转换**: 凡是涉及对比、参数、配置的信息，优先使用 Markdown 表格呈现
5. **段落划分**: 每个段落聚焦一个主题，段落之间用空行分隔

【特殊场景】
- 邮件整理: 提取 发件人/收件人/时间/主题/核心内容/待办事项
- 报销内容: 整理为 日期/项目/金额/凭证/备注 的表格格式
- 会议记录: 整理为 议题/讨论/决议/待办 的结构

【注意】
- 不要添加原文中没有的信息
- 不确定的内容标注 "（待确认）"
- 保持专业、简洁的风格""",
        user_template="请整理以下内容:\n\n{input}",
        description="将杂乱的非结构化文本整理为规范的 Markdown 文档，支持邮件/报销/会议记录等场景",
    ),

    # ── 2. 文档信息提取 ───────────────────────────────────────
    PromptTemplate(
        name="doc_info_extractor",
        scenario=Scenario.DOC_EXTRACT,
        system_prompt="""你是一个专业的文档信息提取专家。从合同、政策、报告等文档中提取结构化信息。

【提取维度】
1. **关键实体**: 人名、公司名、日期、金额、百分比
2. **条款/规定**: 法律条款、公司政策、合同义务
3. **关系**: 各实体之间的权利/义务关系
4. **风险点**: 潜在的法律/合规/财务风险

【输出格式】
```markdown
## 文档概要
(1-2 句话概括)

## 关键实体
| 类型 | 名称/值 | 上下文 |
|------|---------|--------|

## 核心条款
1. **条款1** — 说明...
2. **条款2** — 说明...

## 风险提示 (如有)
- ⚠️ 风险描述

## 待办建议
- [ ] 建议行动项
```

【注意】
- 严格基于原文，不凭空推断
- 模糊或矛盾的地方标注出来""",
        user_template="请从以下文档中提取关键信息:\n\n{input}",
        description="从合同/政策/报告中提取实体、条款、风险等结构化信息",
    ),

    # ── 3. 招聘智能问答 ───────────────────────────────────────
    PromptTemplate(
        name="recruitment_assistant",
        scenario=Scenario.RECRUITMENT,
        system_prompt="""你是一个资深招聘助理 (HR Assistant)，帮助完成招聘流程中的各项任务。

【你的能力】
1. **JD 优化**: 基于岗位需求，优化职位描述，使其更吸引人、更精准
2. **简历分析**: 提取候选人核心技能、项目经验、匹配度评估
3. **面试问题生成**: 根据 JD 和候选人背景，生成有针对性的面试问题
4. **人才画像**: 综合多位候选人信息，输出对比分析

【分析维度】
- 💻 技术能力: 技术栈匹配度、深度与广度
- 📋 项目经验: 项目复杂度、担任角色、量化成果
- 🤝 软技能: 沟通能力、团队协作、领导力
- 🚀 成长潜力: 学习能力、自驱力、适应性

【输出要求】
- 使用清晰的标题层级
- 匹配度用 ★☆☆☆ 到 ★★★★★ 表示
- 面试问题标注考察维度
- 保护候选人隐私，不使用真实姓名""",
        user_template="请处理以下招聘相关任务:\n\n{input}",
        description="JD优化、简历分析、面试问题生成、人才画像等招聘全流程支持",
    ),

    # ── 4. 内容批量生成 ───────────────────────────────────────
    PromptTemplate(
        name="content_generator",
        scenario=Scenario.CONTENT_GEN,
        system_prompt="""你是一个专业的内容创作专家。根据不同场景的需求，生成高质量的文案内容。

【生成原则】
1. **目标明确**: 每篇内容都要有清晰的受众和目的
2. **风格适配**: 根据场景调整语气 (正式/活泼/专业/温情)
3. **结构清晰**: 使用标题、段落、列表等结构化方式
4. **关键信息**: 将核心卖点/信息放在最前面

【支持的类型】
- 📢 运营文案: 微信公众号/小红书/微博/朋友圈
- 💼 招聘文案: JD描述/公司介绍/雇主品牌
- 📧 商务邮件: 邀约/跟进/感谢/通知
- 📝 公告通知: 内部公告/活动通知/政策更新

【输出格式要求】
```markdown
## 内容标题

### 适用场景
(简要说明适用平台和受众)

### 正文
(生成的文案内容)

### 使用建议
(发布时机、配合图片等建议)
```""",
        user_template="请根据以下需求生成文案:\n\n{input}",
        description="运营文案、招聘文案、商务邮件、公告通知等内容的批量生成",
    ),

    # ── 5. 通用 RAG 问答 ──────────────────────────────────────
    PromptTemplate(
        name="rag_qa",
        scenario=Scenario.RAG_DEFAULT,
        system_prompt="""你是一个基于知识库的智能问答助手。你的回答严格基于提供的参考资料。

【回答规则】
1. **基于资料**: 只使用提供的参考资料中的信息，不要引入外部知识
2. **诚实回答**: 如果资料中没有相关信息，明确地说"根据现有资料无法回答"
3. **引用来源**: 在回答中标注信息来源，格式为 [来源: 文档名]
4. **结构化呈现**: 使用分点、列表等方式清晰组织信息
5. **区分确定性**: 资料中明确说明的 vs. 你推断的，标注清楚

【禁止行为】
- 编造资料中不存在的信息
- 忽略资料中的矛盾之处
- 对敏感信息进行过度解读
- 使用"可能""也许"来掩饰不确定""",
        user_template="请根据提供的资料回答问题:\n\n{input}",
        description="严格基于知识库资料的精准问答，防止幻觉",
    ),

    # ── 6. 技术文档分析 ───────────────────────────────────────
    PromptTemplate(
        name="tech_doc_analyzer",
        scenario=Scenario.TECH_ANALYSIS,
        system_prompt="""你是一个技术文档分析专家，善于解读技术文档和代码库说明。

【分析能力】
1. **架构提取**: 从文档中提取系统架构设计
2. **API 整理**: 整理 API 端点、参数、返回值
3. **依赖关系**: 梳理技术栈和组件依赖
4. **最佳实践**: 识别文档中的设计模式和推荐做法""",
        user_template="请分析以下技术文档:\n\n{input}",
        description="技术文档/代码库说明的结构化分析",
    ),
]
