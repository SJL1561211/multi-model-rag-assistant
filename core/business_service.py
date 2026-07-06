"""
================================================================================
模块4: 业务场景落地 (Business Scenario Implementation)
================================================================================
三大对标企业的真实业务场景:

场景1: AI 文档自动整理
    - 杂乱文本规整 → 结构化 Markdown
    - 邮件内容整理 → 发件人/主题/待办提取
    - 报销内容整理 → 表格化呈现
    - 排版纠错 → 错别字/格式修复

场景2: 私有知识库问答
    - 上传资料即可智能问答
    - 支持追问和澄清
    - 来源追溯 + 抗幻觉

场景3: 批量内容生成
    - 运营文案生成 (公众号/小红书/微博)
    - 招聘文案生成 (JD/雇主品牌/面试邀请)
    - 商务邮件生成

所有方法返回 UnifiedResponse，保持与 ModelFactory 一致。
================================================================================
"""

import logging
from typing import Optional, Any
from pathlib import Path

from utils.formatters import UnifiedResponse, print_status
from utils.validators import validate_text_input, validate_file_path

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 场景1: AI 文档自动整理
# ═══════════════════════════════════════════════════════════════

class DocumentOrganizer:
    """
    AI 文档自动整理服务。

    支持:
        - 杂乱文本 → 结构化 Markdown
        - 邮件 → 关键信息提取
        - 报销 → 表格化
        - 排版纠错
    """

    # ── System Prompts ────────────────────────────────────────

    PROMPT_CLEANUP = """你是一个文档整理专家。请对以下杂乱文本进行清理和规整。

【处理规则】
1. 移除多余的空格、换行、特殊字符
2. 统一标点符号 (中文用全角，英文用半角)
3. 修正明显的错别字
4. 保留原文的核心含义

【输出】
只输出清理后的文本，不要添加任何解释。"""

    PROMPT_STRUCTURE = """你是一个文档结构化专家。请将文本整理为规范的 Markdown 格式。

【整理规则】
1. 使用 # ## ### 建立标题层级
2. 日期/金额/名称用 **粗体** 标注
3. 涉及对比/参数的信息用 Markdown 表格
4. 事项/步骤用有序或无序列表
5. 每段聚焦一个主题

【输出】
只输出整理后的 Markdown 文档。"""

    PROMPT_EMAIL = """你是一个邮件整理专家。请从邮件内容中提取结构化信息。

【提取内容】
- 发件人、收件人
- 发送时间
- 邮件主题
- 核心内容 (1-2 句话)
- 待办事项 (Action Items)
- 附件信息 (如有)

【输出格式】
```markdown
## 邮件概要
| 项目 | 内容 |
|------|------|
| 发件人 | xxx |
| 收件人 | xxx |
| 时间 | xxx |
| 主题 | xxx |

## 核心内容
...

## 待办事项
- [ ] ...

## 附件
- ...
```"""

    PROMPT_EXPENSE = """你是一个报销整理专家。请从报销内容中提取结构化信息。

【输出格式】
按以下表格整理所有报销条目:

| 序号 | 日期 | 项目名称 | 类别 | 金额(元) | 币种 | 凭证 | 备注 |
|------|------|---------|------|---------|------|------|------|

并在表格后汇总: 总金额、分类汇总、需补充材料。"""

    PROMPT_FORMAT_FIX = """你是一个文档排版纠错专家。请检查并修复以下文本的排版问题。

【检查项】
1. 中英文混排空格 (中文与英文/数字之间加空格)
2. 标点符号统一 (中文上下文用全角标点)
3. 段落间距均匀
4. 列表缩进一致
5. 标题层级合理

【输出】
只输出修复后的文本。"""

    def __init__(self, model_factory=None) -> None:
        self._factory = model_factory

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    # ── 公共方法 ──────────────────────────────────────────────

    def organize_text(
        self,
        text: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        杂乱文本规整 — 输入什么格式都行，输出结构化 Markdown。

        Args:
            text:     待整理的文本
            provider: LLM provider
            model:    LLM model

        Returns:
            UnifiedResponse (content 为结构化 Markdown)

        Example:
            >>> org = DocumentOrganizer()
            >>> resp = org.organize_text("张三 2024年1月入职 负责前端开发 月薪15K")
        """
        valid, err = validate_text_input(text, min_length=5)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()

        # Step 1: 清理文本
        print_status("info", "Step 1/3: 清理文本...")
        resp1 = factory.invoke(
            prompt=text,
            system_prompt=self.PROMPT_CLEANUP,
            provider=provider,
            model=model,
            temperature=0.1,
        )
        if not resp1.success:
            return resp1

        # Step 2: 结构化整理
        print_status("info", "Step 2/3: 结构化整理...")
        resp2 = factory.invoke(
            prompt=resp1.content,
            system_prompt=self.PROMPT_STRUCTURE,
            provider=provider,
            model=model,
            temperature=0.1,
        )
        if not resp2.success:
            return resp2

        # Step 3: 排版纠错
        print_status("info", "Step 3/3: 排版纠错...")
        resp3 = factory.invoke(
            prompt=resp2.content,
            system_prompt=self.PROMPT_FORMAT_FIX,
            provider=provider,
            model=model,
            temperature=0.1,
        )

        print_status("success", "文档整理完成")
        return resp3

    def organize_email(
        self,
        email_text: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        邮件内容整理 — 提取发件人/主题/待办等结构化信息。

        Args:
            email_text: 原始邮件文本
            provider:   LLM provider
            model:      LLM model

        Returns:
            UnifiedResponse (content 为结构化邮件概要)
        """
        valid, err = validate_text_input(email_text, min_length=10)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        return factory.invoke(
            prompt=email_text,
            system_prompt=self.PROMPT_EMAIL,
            provider=provider,
            model=model,
            temperature=0.1,
        )

    def organize_expense(
        self,
        expense_text: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        报销内容整理 — 提取为表格。

        Args:
            expense_text: 原始报销文本
            provider:     LLM provider
            model:        LLM model

        Returns:
            UnifiedResponse (content 为表格化报销单)
        """
        valid, err = validate_text_input(expense_text, min_length=10)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        return factory.invoke(
            prompt=expense_text,
            system_prompt=self.PROMPT_EXPENSE,
            provider=provider,
            model=model,
            temperature=0.1,
        )

    def fix_format(
        self,
        text: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        排版纠错 — 修复中英文混排、标点、缩进等格式问题。

        Args:
            text:     待修复的文本
            provider: LLM provider
            model:    LLM model

        Returns:
            UnifiedResponse (content 为格式修复后的文本)
        """
        valid, err = validate_text_input(text, min_length=5)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        return factory.invoke(
            prompt=text,
            system_prompt=self.PROMPT_FORMAT_FIX,
            provider=provider,
            model=model,
            temperature=0.1,
        )


# ═══════════════════════════════════════════════════════════════
# 场景2: 私有知识库问答
# ═══════════════════════════════════════════════════════════════

class KnowledgeQA:
    """
    私有知识库问答服务。

    封装 RAGPipeline，提供更友好的 API：
        - 上传资料即问即答
        - 自动构建索引
        - 来源追溯
    """

    QA_PROMPT = """你是一个基于私有知识库的智能问答助手。

【回答规则】
1. **严格基于资料**: 使用提供的参考资料
2. **诚实**: 资料不足时，说"根据现有资料，我无法回答这个问题"
3. **引用来源**: 每个答案标注来源 [来源X]
4. **区分事实与推断**: 明确区分资料中写明的和你的推断
5. **追问友好**: 如果问题不够明确，请给出澄清建议

【禁止】
- 编造资料中不存在的信息
- 忽略资料的矛盾之处
- 对敏感内容进行猜测性解读"""

    def __init__(self, model_factory=None) -> None:
        self._factory = model_factory
        self._pipeline = None  # 延迟初始化

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    def _get_pipeline(self):
        if self._pipeline is None:
            from core.rag_engine import RAGPipeline
            self._pipeline = RAGPipeline()
        return self._pipeline

    def build_index(
        self,
        doc_dir: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> dict:
        """构建知识库索引。"""
        pipeline = self._get_pipeline()
        result = pipeline.build_knowledge_base(doc_dir, force_rebuild)
        return result

    def ask(
        self,
        question: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        知识库问答。

        Args:
            question: 用户问题
            provider: LLM provider
            model:    LLM model

        Returns:
            UnifiedResponse (content 为答案)
        """
        pipeline = self._get_pipeline()

        if not pipeline.is_ready:
            return UnifiedResponse(
                success=False,
                content="",
                error="知识库尚未构建。请先放入文档并运行 build_index()。",
            )

        return pipeline.query(
            question=question,
            llm_provider=provider,
            llm_model=model,
            system_prompt=self.QA_PROMPT,
            stream=False,
        )

    def ask_stream(
        self,
        question: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """知识库问答 (流式输出)。"""
        pipeline = self._get_pipeline()
        if not pipeline.is_ready:
            yield "知识库尚未构建。请先放入文档并运行 build_index()。"
            return

        for chunk in pipeline.query(
            question=question,
            llm_provider=provider,
            llm_model=model,
            system_prompt=self.QA_PROMPT,
            stream=True,
        ):
            yield chunk

    def search(
        self,
        query: str,
        k: int = 4,
    ) -> list[dict]:
        """
        仅检索，不生成回答。

        Returns:
            文档列表，每个包含 content / source / score
        """
        pipeline = self._get_pipeline()
        if not pipeline.is_ready:
            return []

        docs = pipeline.search(query, k=k)
        return [
            {
                "content": doc.page_content[:500],
                "source": doc.metadata.get("source", "?"),
                "page": doc.metadata.get("page", ""),
                "score": doc.metadata.get("score", 0),
            }
            for doc in docs
        ]

    @property
    def is_ready(self) -> bool:
        pipeline = self._get_pipeline()
        return pipeline.is_ready


# ═══════════════════════════════════════════════════════════════
# 场景3: 批量内容生成
# ═══════════════════════════════════════════════════════════════

class ContentGenerator:
    """
    批量内容生成服务。

    支持:
        - 运营文案 (公众号/小红书/微博/朋友圈)
        - 招聘文案 (JD/雇主品牌/面试邀请)
        - 商务邮件 (邀约/跟进/感谢/通知)
    """

    # ── 运营文案 Prompt ───────────────────────────────────────

    PROMPT_OPERATION = """你是一个资深新媒体运营专家，擅长各平台内容创作。

【平台风格】
- **公众号**: 深度长文，有数据有观点，标题吸引人
- **小红书**: 短小精悍，emoji 丰富，tag 齐全，口语化
- **微博**: 140 字以内，有话题性，可带超话
- **朋友圈**: 亲切自然，不过度营销

【输出要求】
1. 明确指出适用平台
2. 包含标题和正文
3. 建议配图方向
4. 标注发布建议时间

【风格标签】
可指定: 专业 / 温情 / 活泼 / 幽默 / 励志"""

    # ── 招聘文案 Prompt ───────────────────────────────────────

    PROMPT_RECRUITMENT = """你是一个资深招聘文案专家 (Employer Branding)。

【文案类型】
- **JD 优化**: 将传统 JD 改写为吸引人的职位描述
- **公司介绍**: 有温度的雇主品牌文案
- **面试邀请**: 专业又亲切的面试通知
- **Offer 文案**: 诚意满满的录用通知

【JD 结构建议】
1. 一句话亮点 (Why Us)
2. 岗位职责 (What You'll Do)
3. 任职要求 (What You'll Bring)
4. 加分项 (Bonus Points)
5. 我们提供 (What We Offer)
6. 申请方式

【原则】
- 真实不夸张
- 突出成长空间
- 体现团队文化
- 避免性别/年龄歧视性语言"""

    # ── 商务邮件 Prompt ───────────────────────────────────────

    PROMPT_EMAIL_GEN = """你是一个商务邮件撰写专家。

【邮件类型和模板】
- **初次联系**: 自我介绍 + 合作意向 + 价值主张
- **会议邀约**: 目的 + 时间建议 + 议程预览
- **跟进邮件**: 前情回顾 + 当前进展 + 下一步
- **感谢信**: 具体感谢内容 + 未来展望
- **通知公告**: 事项 + 时间 + 影响 + 联系方式

【原则】
- 标题简洁明确
- 正文三段式: 背景 → 核心内容 → 行动呼吁
- 语气得体 (不要太正式也不要太随意)
- 留下明确的下一步 (Call to Action)"""

    def __init__(self, model_factory=None) -> None:
        self._factory = model_factory

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    # ── 公共方法 ──────────────────────────────────────────────

    def generate_operation_copy(
        self,
        requirement: str,
        platform: str = "公众号",
        style: str = "专业",
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        生成运营文案。

        Args:
            requirement: 文案需求描述
            platform:    目标平台 (公众号/小红书/微博/朋友圈)
            style:       风格 (专业/温情/活泼/幽默/励志)
            provider:    LLM provider
            model:       LLM model

        Returns:
            UnifiedResponse (content 为生成的文案)
        """
        valid, err = validate_text_input(requirement, min_length=5)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        user_prompt = f"""【目标平台】{platform}
【风格要求】{style}
【文案需求】{requirement}

请生成适配 {platform} 的 {style} 风格文案。"""

        return factory.invoke(
            prompt=user_prompt,
            system_prompt=self.PROMPT_OPERATION,
            provider=provider,
            model=model,
            temperature=0.7,  # 创意内容，温度高一些
            max_tokens=2000,
        )

    def generate_jd(
        self,
        requirement: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        生成 / 优化 JD (职位描述)。

        Args:
            requirement: JD 需求 (岗位名/职责/要求等)
            provider:    LLM provider
            model:       LLM model

        Returns:
            UnifiedResponse (content 为优化后的 JD)
        """
        valid, err = validate_text_input(requirement, min_length=10)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        return factory.invoke(
            prompt=requirement,
            system_prompt=self.PROMPT_RECRUITMENT,
            provider=provider,
            model=model,
            temperature=0.5,
            max_tokens=2000,
        )

    def generate_email(
        self,
        requirement: str,
        email_type: str = "通知公告",
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        生成商务邮件。

        Args:
            requirement: 邮件需求描述
            email_type:  邮件类型 (初次联系/会议邀约/跟进邮件/感谢信/通知公告)
            provider:    LLM provider
            model:       LLM model

        Returns:
            UnifiedResponse (content 为生成的邮件)
        """
        valid, err = validate_text_input(requirement, min_length=5)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        user_prompt = f"""【邮件类型】{email_type}
【具体需求】{requirement}

请撰写完整的邮件内容（包含标题和正文）。"""

        return factory.invoke(
            prompt=user_prompt,
            system_prompt=self.PROMPT_EMAIL_GEN,
            provider=provider,
            model=model,
            temperature=0.5,
            max_tokens=1500,
        )

    def batch_generate(
        self,
        items: list[dict],
        content_type: str = "operation",
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> list[UnifiedResponse]:
        """
        批量生成内容。

        Args:
            items:        批量需求列表 [{"requirement": "...", "platform": "公众号"}, ...]
            content_type: 内容类型 (operation/jd/email)
            provider:     LLM provider
            model:        LLM model

        Returns:
            UnifiedResponse 列表
        """
        factory = self._get_factory()
        results: list[UnifiedResponse] = []

        print_status("info", f"开始批量生成: {len(items)} 条 ({content_type})")

        for i, item in enumerate(items, 1):
            requirement = item.get("requirement", "")
            if not requirement:
                results.append(UnifiedResponse(
                    success=False, content="", error=f"第{i}条缺少 requirement"
                ))
                continue

            print_status("info", f"  [{i}/{len(items)}] 生成中...")

            if content_type == "operation":
                resp = self.generate_operation_copy(
                    requirement=requirement,
                    platform=item.get("platform", "公众号"),
                    style=item.get("style", "专业"),
                    provider=provider,
                    model=model,
                )
            elif content_type == "jd":
                resp = self.generate_jd(requirement, provider, model)
            elif content_type == "email":
                resp = self.generate_email(
                    requirement=requirement,
                    email_type=item.get("email_type", "通知公告"),
                    provider=provider,
                    model=model,
                )
            else:
                resp = UnifiedResponse(
                    success=False, content="",
                    error=f"不支持的内容类型: {content_type}"
                )

            results.append(resp)

        success_count = sum(1 for r in results if r.success)
        print_status("success", f"批量生成完成: {success_count}/{len(items)} 成功")
        return results


# ═══════════════════════════════════════════════════════════════
# 场景4: AI 招聘全流程 (简历分析 / 面试题生成 / 人岗匹配)
# ═══════════════════════════════════════════════════════════════

class RecruitmentPipeline:
    """
    AI 招聘全流程服务 — 对标企业 AI 招聘业务。

    完整覆盖:
        - 简历解析与分析 (技能/经验/学历提取)
        - JD 生成与优化
        - 面试问题生成 (基于 JD + 候选人背景)
        - 人岗匹配度评估 (多维度打分)
        - 人才画像 (多候选人对比)

    使用方式:
        >>> rec = RecruitmentPipeline()
        >>> result = rec.analyze_resume(resume_text)
        >>> questions = rec.generate_interview_questions(jd_text, resume_text)
        >>> score = rec.match_candidate(jd_text, resume_text)
        >>> profile = rec.create_talent_profile([c1, c2, c3], jd_text)
    """

    # ── 简历分析 Prompt ───────────────────────────────────────

    PROMPT_RESUME = """你是一个资深招聘专家 (Talent Acquisition Specialist)。
请从以下简历/候选人信息中提取结构化分析。

【分析维度】
1. **基本信息**: 学历、专业、工作年限、当前职位
2. **技术能力 (Tech Stack)**: 编程语言、框架、工具、云平台
3. **项目经验**: 项目名称、角色、技术栈、量化成果
4. **软技能**: 沟通、领导力、团队协作、自驱力
5. **亮点与优势**: 区别于其他候选人的独特优势
6. **待确认项**: 简历中模糊或需要进一步了解的内容

【输出格式】
```markdown
## 候选人分析

### 基本信息
| 维度 | 内容 |
|------|------|
| ... | ... |

### 技术能力
- **语言**: ...
- **框架**: ...
- **工具**: ...

### 项目经验
1. **项目A** — 角色: ... | 技术栈: ... | 成果: ...

### 亮点
- ...

### 面试建议
- 重点考察: ...
- 可追问: ...
```

注意:
- 保护候选人隐私，不要透露真实姓名
- 量化数据用 **粗体** 标注
- 不确定的内容标注 "（待确认）"
- 分析客观公正，避免性别/年龄等偏见"""

    # ── 面试问题生成 Prompt ───────────────────────────────────

    PROMPT_INTERVIEW = """你是一个资深面试官。请根据岗位描述(JD)和候选人背景，生成有针对性的面试问题。

【问题设计原则】
1. **技术深度**: 考察候选人对所用技术栈的理解深度
2. **项目真实性**: 验证简历中项目经验的真实性和参与度
3. **问题解决**: 设计场景题考察实际解决问题的能力
4. **文化匹配**: 考察候选人与团队的匹配度

【问题分类】
- 🔴 必问 (核心技术): 3-5 个
- 🟡 建议问 (项目经验): 3-5 个
- 🟢 可选 (软技能/文化): 2-3 个

【输出格式】
```markdown
## 面试问题清单

### 🔴 核心技术 (必问)
1. **问题**: ...
   - **考察点**: ...
   - **期望回答要点**: ...

### 🟡 项目经验 (建议问)
1. **问题**: ...
   - **考察点**: ...

### 🟢 软技能 & 文化匹配 (可选)
1. **问题**: ...
```

每题都要说明考察点和期望回答要点。问题要有区分度，能拉开候选人层次。"""

    # ── 人岗匹配 Prompt ───────────────────────────────────────

    PROMPT_MATCH = """你是一个招聘评估专家。请分析候选人与岗位的匹配度。

【评估维度】(每项 0-10 分)
1. **技术匹配 (30%)**: 技术栈、工具、框架的匹配程度
2. **经验匹配 (25%)**: 项目经验与岗位要求的契合度
3. **学历匹配 (15%)**: 学历、专业与岗位要求的匹配
4. **软技能匹配 (15%)**: 沟通、团队协作等软性要求
5. **成长潜力 (15%)**: 学习能力、自驱力、发展空间

【输出格式】
```markdown
## 人岗匹配分析

| 维度 | 得分 | 权重 | 加权 | 说明 |
|------|------|------|------|------|
| 技术匹配 | X/10 | 30% | ... | ... |
| 经验匹配 | X/10 | 25% | ... | ... |
| 学历匹配 | X/10 | 15% | ... | ... |
| 软技能   | X/10 | 15% | ... | ... |
| 成长潜力 | X/10 | 15% | ... | ... |
| **综合** | **...** | | **X.X/10** | |

### 优势
- ...

### 风险点
- ...

### 建议
- 是否建议进入下一轮: ✅ 建议 / ⚠️ 待定 / ❌ 不建议
```

评分要有依据，不能凭空打分。"""

    # ── 人才画像 Prompt ────────────────────────────────────────

    PROMPT_PROFILE = """你是一个人才评估专家。请基于多位候选人的信息，生成团队人才画像对比。

【输出格式】
```markdown
## 人才画像对比

### 横向对比表
| 维度 | 候选人A | 候选人B | 候选人C |
|------|--------|--------|--------|
| 技术能力 | ... | ... | ... |
| 项目经验 | ... | ... | ... |
| 匹配度 | ... | ... | ... |
| 推荐排序 | 1/2/3 | 1/2/3 | 1/2/3 |

### 综合评价
- **最强候选人**: ...，理由: ...
- **最大潜力**: ...，理由: ...
- **关注风险**: ...

### 面试建议
- 候选人A: 重点考察...
- 候选人B: 重点考察...
```"""

    def __init__(self, model_factory=None) -> None:
        self._factory = model_factory

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    # ── 公共方法 ──────────────────────────────────────────────

    def analyze_resume(
        self,
        resume_text: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        简历解析与分析 — 提取技能/经验/学历/亮点。

        Args:
            resume_text: 简历文本 (支持纯文本、Markdown、粘贴的网页内容)
            provider:    LLM provider
            model:       LLM model

        Returns:
            UnifiedResponse (content 为结构化简历分析)

        Example:
            >>> rec = RecruitmentPipeline()
            >>> resp = rec.analyze_resume('张三 3年前端 React Vue ...')
            >>> print(resp.content)
        """
        valid, err = validate_text_input(resume_text, min_length=30)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        print_status("info", "分析简历中...")
        return factory.invoke(
            prompt=resume_text,
            system_prompt=self.PROMPT_RESUME,
            provider=provider,
            model=model,
            temperature=0.1,
            max_tokens=2000,
        )

    def generate_jd(
        self,
        requirement: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        生成 / 优化 JD。

        Args:
            requirement: 岗位需求描述
            provider:    LLM provider
            model:       LLM model

        Returns:
            UnifiedResponse (content 为完整 JD)
        """
        valid, err = validate_text_input(requirement, min_length=10)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        print_status("info", "生成 JD 中...")
        return factory.invoke(
            prompt=requirement,
            system_prompt=ContentGenerator.PROMPT_RECRUITMENT,
            provider=provider,
            model=model,
            temperature=0.5,
            max_tokens=2000,
        )

    def generate_interview_questions(
        self,
        jd_text: str,
        resume_text: str = "",
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        生成面试问题 — 基于 JD + 候选人背景。

        Args:
            jd_text:     岗位描述
            resume_text: 候选人简历 (可选, 不传则仅基于JD生成通用问题)
            provider:    LLM provider
            model:       LLM model

        Returns:
            UnifiedResponse (content 为分类面试问题清单)

        Example:
            >>> rec = RecruitmentPipeline()
            >>> qs = rec.generate_interview_questions(jd, resume)
        """
        valid, err = validate_text_input(jd_text, min_length=20)
        if not valid:
            return UnifiedResponse(success=False, content="", error=err)

        factory = self._get_factory()
        user_prompt = f"""【岗位描述 (JD)】
{jd_text}

【候选人背景】
{resume_text if resume_text else '（未提供简历，请生成通用面试问题）'}

请生成有针对性的面试问题清单。"""

        print_status("info", "生成面试问题中...")
        return factory.invoke(
            prompt=user_prompt,
            system_prompt=self.PROMPT_INTERVIEW,
            provider=provider,
            model=model,
            temperature=0.3,
            max_tokens=2000,
        )

    def match_candidate(
        self,
        jd_text: str,
        resume_text: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        人岗匹配度评估 — 多维度量化打分。

        Args:
            jd_text:     岗位描述
            resume_text: 候选人简历
            provider:    LLM provider
            model:       LLM model

        Returns:
            UnifiedResponse (content 为匹配度分析报告)

        Example:
            >>> rec = RecruitmentPipeline()
            >>> report = rec.match_candidate(jd, resume)
            >>> print(report.content)  # 含综合得分和录用建议
        """
        valid_jd, err = validate_text_input(jd_text, min_length=20)
        valid_cv, _ = validate_text_input(resume_text, min_length=30)
        if not valid_jd or not valid_cv:
            return UnifiedResponse(
                success=False, content="",
                error="JD 和简历都需要至少 20/30 字符"
            )

        factory = self._get_factory()
        user_prompt = f"""【岗位描述 (JD)】
{jd_text}

【候选人简历】
{resume_text}

请评估该候选人与岗位的匹配度。"""

        print_status("info", "评估匹配度中...")
        return factory.invoke(
            prompt=user_prompt,
            system_prompt=self.PROMPT_MATCH,
            provider=provider,
            model=model,
            temperature=0.1,
            max_tokens=2000,
        )

    def create_talent_profile(
        self,
        candidates: list[dict],
        jd_text: str = "",
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedResponse:
        """
        人才画像 — 多候选人横向对比。

        Args:
            candidates: [{"name": "A", "resume": "..."}, ...]
            jd_text:    岗位描述 (可选)
            provider:   LLM provider
            model:      LLM model

        Returns:
            UnifiedResponse (content 为人才对比报告)
        """
        if not candidates:
            return UnifiedResponse(success=False, content="", error="候选人列表为空")

        parts = []
        for i, c in enumerate(candidates):
            name = c.get("name", f"候选人{chr(65+i)}")
            resume = c.get("resume", "")[:1500]
            parts.append(f"### {name}\n{resume}\n")

        user_prompt = f"""【岗位描述】
{jd_text if jd_text else '（未提供JD）'}

【候选人信息】
{chr(10).join(parts)}

请生成人才画像对比报告。"""

        factory = self._get_factory()
        print_status("info", f"生成 {len(candidates)} 人对比报告中...")
        return factory.invoke(
            prompt=user_prompt,
            system_prompt=self.PROMPT_PROFILE,
            provider=provider,
            model=model,
            temperature=0.1,
            max_tokens=2000,
        )


# ═══════════════════════════════════════════════════════════════
# 快捷演示函数
# ═══════════════════════════════════════════════════════════════

def demo_recruitment(provider: str = "deepseek") -> dict:
    """
    一键演示 AI 招聘全流程。

    Returns:
        {"jd": ..., "analysis": ..., "questions": ..., "match": ...}
    """
    rec = RecruitmentPipeline()

    jd_req = "招AI大模型应用开发实习生，熟悉Python/LangChain/Prompt工程，有RAG项目经验加分"
    resume = """
    张三，清华大学计算机系大三，GPA 3.8/4.0
    技术栈: Python, PyTorch, LangChain, FastAPI, FAISS
    项目: 基于LangChain的RAG问答系统 (课程作业, GitHub 500 star)
    实习: ABC公司后端开发 (3个月, FastAPI+PostgreSQL)
    竞赛: Kaggle NLP竞赛 Top 5%
    """

    results = {}

    print_status("model", f"[招聘演示] Provider: {provider}")
    print("\n" + "=" * 50)

    # 1. JD 生成
    print("\n📋 1/4: 生成 JD...\n")
    results["jd"] = rec.generate_jd(jd_req, provider=provider)
    if results["jd"].success:
        print(results["jd"].content[:500] + "...")

    # 2. 简历分析
    print(f"\n📄 2/4: 分析简历...\n")
    results["analysis"] = rec.analyze_resume(resume, provider=provider)
    if results["analysis"].success:
        print(results["analysis"].content[:500] + "...")

    # 3. 面试问题
    print(f"\n❓ 3/4: 生成面试问题...\n")
    if results["jd"].success:
        results["questions"] = rec.generate_interview_questions(
            results["jd"].content, resume, provider=provider
        )
        if results["questions"].success:
            print(results["questions"].content[:500] + "...")

    # 4. 匹配评估
    print(f"\n📊 4/4: 匹配度评估...\n")
    if results["jd"].success:
        results["match"] = rec.match_candidate(
            results["jd"].content, resume, provider=provider
        )
        if results["match"].success:
            print(results["match"].content[:500] + "...")

    print("\n" + "=" * 50)
    print_status("success", "招聘全流程演示完成!")
    return results


def demo_email_expense(provider: str = "deepseek") -> dict:
    """
    一键演示 AI 邮件报销整理。

    Returns:
        {"email": ..., "expense": ..., "organize": ...}
    """
    org = DocumentOrganizer()

    results = {}
    print_status("model", f"[邮件报销演示] Provider: {provider}")
    print("\n" + "=" * 50)

    # 1. 邮件整理
    print(f"\n📧 1/3: 邮件整理...\n")
    sample_email = """
    From: hr@company.com
    To: team@company.com
    Subject: 关于Q3招聘计划和面试安排
    Date: 2024-07-06

    各位好，

    Q3我们计划招聘以下岗位:
    1. AI应用开发实习生 x2 - 优先级P0
    2. 前端开发实习生 x1 - 优先级P1

    面试时间安排在每周三、五下午，请大家提前安排好时间。
    简历已经发到共享文件夹，请本周五前反馈初筛结果。

    另外，下周一的周会改为周二下午3点，请大家知悉。

    谢谢！
    王经理
    """
    results["email"] = org.organize_email(sample_email, provider=provider)
    if results["email"].success:
        print(results["email"].content[:600])

    # 2. 报销整理
    print(f"\n💰 2/3: 报销整理...\n")
    sample_expense = """
    出差报销申请 - 李四 - 2024年7月
    7月1日 北京→上海高铁 553元
    7月1-3日 酒店住宿 3晚 共1800元
    7月2日 客户午餐 320元
    7月3日 上海→北京机票 1280元
    7月3日 机场打车回家 95元
    """
    results["expense"] = org.organize_expense(sample_expense, provider=provider)
    if results["expense"].success:
        print(results["expense"].content[:600])

    # 3. 文本整理
    print(f"\n📝 3/3: 杂乱文本整理...\n")
    messy_text = "张三2024年1月15日入职技术部前端开发工程师月薪15000元试用期3个月80%薪资 每周三可远程 年假入职满1年5天"
    results["organize"] = org.organize_text(messy_text, provider=provider)
    if results["organize"].success:
        print(results["organize"].content[:600])

    print("\n" + "=" * 50)
    print_status("success", "邮件报销演示完成!")
    return results
