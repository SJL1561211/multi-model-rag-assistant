#!/usr/bin/env python3
"""
================================================================================
Multi-Model RAG Intelligent Office Assistant — CLI 入口
多模型 RAG 智能办公助手
================================================================================
"""

import argparse
import sys
import io
import os
from pathlib import Path

# ── Windows 终端编码修复 (必须在最前面) ──────────────────────
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")
    os.environ["PYTHONIOENCODING"] = "utf-8"

# 确保项目根在 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from core.model_factory import ModelFactory
from core.prompt_engine import (
    PromptLibrary,
    PromptComparator,
    PromptOptimizer,
    Scenario,
)
from core.rag_engine import RAGPipeline
from core.business_service import (
    DocumentOrganizer,
    KnowledgeQA,
    ContentGenerator,
)
from utils.formatters import (
    UnifiedResponse,
    print_table,
    print_status,
    format_document_context,
)
from utils.validators import validate_text_input
from utils.logger import setup_logger


# ═══════════════════════════════════════════════════════════════
# Banner
# ═══════════════════════════════════════════════════════════════

BANNER = r"""
  ╔══════════════════════════════════════════════════════════╗
  ║     🤖  Multi-Model RAG Intelligent Office Assistant    ║
  ║              多模型 RAG 智能办公助手 v2.0                 ║
  ║                                                        ║
  ║   OpenAI · 智谱GLM · 通义千问 · DeepSeek · 豆包        ║
  ║   LangChain · FAISS · Prompt Engineering               ║
  ╚══════════════════════════════════════════════════════════╝
"""


# ═══════════════════════════════════════════════════════════════
# 命令实现
# ═══════════════════════════════════════════════════════════════

def cmd_models() -> None:
    """列出所有支持的模型。"""
    models = ModelFactory.list_models()
    rows = []
    for provider, model_list in models.items():
        for m in model_list:
            rows.append([provider, m])
    print_table("支持的模型列表", ["Provider", "Model"], rows)


def cmd_check() -> None:
    """检查环境配置状态。"""
    settings = get_settings()
    rows = []
    for p in settings.all_providers:
        configured = "✅" if settings.validate_provider(p) else "❌"  # type: ignore[arg-type]
        rows.append([p, settings.get_default_model(p), configured])  # type: ignore[arg-type]
    print_table("API 配置状态", ["Provider", "默认模型", "已配置"], rows)

    kb_ready = os.path.exists(
        os.path.join(settings.VECTOR_STORE_PATH, "index.faiss")
    )
    print_status(
        "success" if kb_ready else "warn",
        f"知识库: {'已就绪' if kb_ready else '未构建 (python main.py build)'}",
    )
    print_status("info", f"默认模型: {settings.DEFAULT_PROVIDER} / {settings.DEFAULT_MODEL}")


def cmd_build(args: argparse.Namespace) -> None:
    """构建 RAG 知识库。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先在 .env 中配置 API Key")
        return

    print(BANNER)

    # 文档目录：优先用 --dir 参数，否则用默认配置
    if args.dir:
        kb_dir = Path(args.dir)
        print_status("info", f"扫描目录: {kb_dir}")
    else:
        kb_dir = settings.KNOWLEDGE_BASE_DIR
    kb_dir.mkdir(parents=True, exist_ok=True)

    doc_count = sum(
        1 for f in kb_dir.iterdir()
        if f.suffix.lower() in [".pdf", ".txt", ".docx", ".md"]
    )
    if doc_count == 0 and not args.force_rebuild:
        print_status("warn", f"目录 ({kb_dir}) 中没有文档文件")
        print_status("info", "请放入 PDF/TXT/DOCX/MD 文件后重新运行")
        return

    pipeline = RAGPipeline()
    result = pipeline.build_knowledge_base(
        doc_dir=str(kb_dir),
        force_rebuild=args.force_rebuild,
    )

    if result["status"] == "empty":
        print_status("warn", "未发现可处理的文档")
    else:
        print_status("success",
            f"知识库就绪! 文档: {result['document_count']} 页, "
            f"块: {result['chunk_count']}, 向量: {result['index_size']}"
        )


def cmd_ask(args: argparse.Namespace) -> None:
    """RAG 问答。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先配置 API Key")
        return

    pipeline = RAGPipeline()
    if not pipeline.is_ready:
        print_status("error", "知识库未构建, 请先运行: python main.py build")
        return

    provider = args.provider or settings.DEFAULT_PROVIDER
    model = args.model or settings.DEFAULT_MODEL
    print_status("model", f"{provider}/{model}")

    print("\n" + "─" * 50)
    if args.stream:
        print("🤖 回答:\n")
        for chunk in pipeline.query(
            question=args.question,
            llm_provider=provider,
            llm_model=model,
            stream=True,
        ):
            print(chunk, end="", flush=True)
        print("\n" + "─" * 50)
    else:
        resp = pipeline.query(
            question=args.question,
            llm_provider=provider,
            llm_model=model,
        )
        print(f"🤖 回答:\n\n{resp.content}")
        print("─" * 50)
        if resp.tokens_used:
            print_status("info", f"Token: ~{resp.tokens_used} | 耗时: {resp.latency_ms:.0f}ms")


def cmd_organize(args: argparse.Namespace) -> None:
    """文档整理。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先配置 API Key")
        return

    text = args.text
    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8")
        except Exception as e:
            print_status("error", f"读取文件失败: {e}")
            return

    valid, err = validate_text_input(text, min_length=10)
    if not valid:
        print_status("error", err)
        return

    org = DocumentOrganizer()
    print_status("info", "开始整理文档...")
    resp = org.organize_text(
        text,
        provider=args.provider,
        model=args.model,
    )

    if resp.success:
        print("\n" + "─" * 50)
        print(resp.content)
        print("─" * 50)
        print_status("success", f"整理完成 ({resp.latency_ms:.0f}ms)")
    else:
        print_status("error", resp.error)


def cmd_gen_operation(args: argparse.Namespace) -> None:
    """运营文案生成。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先配置 API Key")
        return

    gen = ContentGenerator()
    print_status("info", f"生成 {args.platform} {args.style}风格 文案...")
    resp = gen.generate_operation_copy(
        requirement=args.requirement,
        platform=args.platform,
        style=args.style,
        provider=args.provider,
        model=args.model,
    )
    if resp.success:
        print("\n" + "─" * 50)
        print(resp.content)
        print("─" * 50)
    else:
        print_status("error", resp.error)


def cmd_gen_jd(args: argparse.Namespace) -> None:
    """JD 生成。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先配置 API Key")
        return

    gen = ContentGenerator()
    print_status("info", "生成 JD...")
    resp = gen.generate_jd(
        requirement=args.requirement,
        provider=args.provider,
        model=args.model,
    )
    if resp.success:
        print("\n" + "─" * 50)
        print(resp.content)
        print("─" * 50)
    else:
        print_status("error", resp.error)


def cmd_gen_email(args: argparse.Namespace) -> None:
    """邮件生成。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先配置 API Key")
        return

    gen = ContentGenerator()
    print_status("info", f"生成 {args.email_type} 邮件...")
    resp = gen.generate_email(
        requirement=args.requirement,
        email_type=args.email_type,
        provider=args.provider,
        model=args.model,
    )
    if resp.success:
        print("\n" + "─" * 50)
        print(resp.content)
        print("─" * 50)
    else:
        print_status("error", resp.error)


def cmd_chat(args: argparse.Namespace) -> None:
    """交互式对话。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先配置 API Key")
        return

    print(BANNER)

    # RAG 模式
    pipeline = RAGPipeline()
    rag_mode = pipeline.is_ready

    if rag_mode:
        print_status("success", "RAG 知识库已就绪")
    else:
        print_status("warn", "知识库未构建, 使用纯 LLM 模式 (无 RAG)")

    factory = ModelFactory()
    provider = args.provider or settings.DEFAULT_PROVIDER
    model = args.model or settings.DEFAULT_MODEL
    print_status("model", f"{provider} / {model}")
    print_status("info", "输入 'exit' 退出, 'clear' 清屏\n")

    while True:
        try:
            user_input = input("💬 你: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 再见!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "退出"):
            print("👋 再见!")
            break
        if user_input.lower() in ("clear", "清屏"):
            os.system("cls" if os.name == "nt" else "clear")
            continue

        print("\n🤖 助手: ", end="", flush=True)
        try:
            if rag_mode:
                for chunk in pipeline.query(
                    question=user_input,
                    llm_provider=provider,
                    llm_model=model,
                    stream=True,
                ):
                    print(chunk, end="", flush=True)
            else:
                for chunk in factory.stream(
                    prompt=user_input,
                    provider=provider,
                    model=model,
                ):
                    print(chunk, end="", flush=True)
        except Exception as e:
            print(f"\n[错误: {e}]")
        print("\n")


def cmd_demo(args: argparse.Namespace) -> None:
    """完整演示。"""
    settings = get_settings()
    if not settings.validate():
        print_status("error", "请先在 .env 中配置 API Key")
        return

    print(BANNER)
    provider = args.provider or settings.DEFAULT_PROVIDER
    model = args.model or settings.DEFAULT_MODEL
    print_status("model", f"{provider} / {model}")
    print()

    # ── Demo 1: 模型调用 ──
    print("═" * 50)
    print("📌 演示1: 多模型统一调用")
    factory = ModelFactory()
    resp = factory.invoke(
        prompt="用一句话介绍你自己",
        provider=provider,
        model=model,
        temperature=0.1,
    )
    print(f"  响应: {resp.content[:200]}...")
    print(f"  模型: {resp.model} | Token: {resp.tokens_used} | 耗时: {resp.latency_ms:.0f}ms")
    print()

    # ── Demo 2: Prompt 对比 ──
    print("═" * 50)
    print("📌 演示2: Prompt 模板库")
    lib = PromptLibrary()
    for name in lib.list_all()[:5]:
        tmpl = lib.get(name)
        print(f"  [{tmpl.scenario.value}] {name} (v{tmpl.version}) - {tmpl.description[:50]}...")
    print()

    # ── Demo 3: 文档整理 ──
    print("═" * 50)
    print("📌 演示3: AI 文档整理")
    sample_text = "张三 2024年1月入职 负责前端开发 月薪15K 电话13800138000"
    org = DocumentOrganizer()
    resp = org.organize_text(sample_text, provider=provider, model=model)
    if resp.success:
        print(resp.content[:400])
    print()

    # ── Demo 4: 内容生成 ──
    print("═" * 50)
    print("📌 演示4: 内容批量生成")
    gen = ContentGenerator()
    resp = gen.generate_operation_copy(
        requirement="AI 助手产品发布，目标用户是HR",
        platform="公众号",
        style="专业",
        provider=provider,
        model=model,
    )
    if resp.success:
        print(resp.content[:400] + "...")
    print()

    # ── Demo 5: RAG (如果有知识库) ──
    pipeline = RAGPipeline()
    if pipeline.is_ready:
        print("═" * 50)
        print("📌 演示5: RAG 知识库问答")
        resp = pipeline.query(
            question="公司的年假政策是什么？",
            llm_provider=provider,
            llm_model=model,
        )
        if resp.success:
            print(resp.content[:500])
    else:
        print("═" * 50)
        print("📌 演示5: RAG 知识库 (跳过了, 请先 build)")

    print("\n" + "═" * 50)
    print_status("success", "演示完成! 试试 python main.py chat 进入交互模式")


def cmd_test(args: argparse.Namespace) -> None:
    """运行功能自检。"""
    print(BANNER)
    print_status("info", "运行功能自检...\n")

    settings = get_settings()
    all_ok = True

    # 检查1: 配置
    if settings.validate():
        print_status("success", f"配置检查: {settings.DEFAULT_PROVIDER} 已配置")
    else:
        print_status("warn", f"配置检查: {settings.DEFAULT_PROVIDER} 未配置 (仅验证逻辑)")
        all_ok = False

    # 检查2: 模块导入
    checks = [
        ("ModelFactory", lambda: ModelFactory() is not None),
        ("PromptLibrary", lambda: len(PromptLibrary()) > 0),
        ("DocumentLoader", lambda: DocumentLoader.SUPPORTED_FORMATS),
        ("ContentGenerator", lambda: ContentGenerator() is not None),
    ]
    for name, fn in checks:
        try:
            fn()
            print_status("success", f"模块: {name}")
        except Exception as e:
            print_status("error", f"模块: {name} - {e}")
            all_ok = False

    # 检查3: 向量库路径
    vs_path = settings.VECTOR_STORE_PATH
    kb_ready = os.path.exists(os.path.join(vs_path, "index.faiss"))
    if kb_ready:
        print_status("success", f"知识库: 已就绪 ({vs_path})")
    else:
        print_status("warn", f"知识库: 未构建 ({vs_path})")

    print()
    if all_ok:
        print_status("success", "核心模块自检全部通过!")
    else:
        print_status("warn", "部分检查未通过, 请检查配置")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="多模型 RAG 智能办公助手",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py models              # 查看模型
  python main.py check               # 检查配置
  python main.py build               # 构建知识库
  python main.py ask "年假几天?"      # RAG 问答
  python main.py organize "文本"      # 文档整理
  python main.py gen-op "产品发布文案" # 运营文案
  python main.py gen-jd "招Python后端" # 生成JD
  python main.py chat                # 交互对话
  python main.py demo                # 完整演示
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # models
    subparsers.add_parser("models", help="查看模型列表")

    # check
    subparsers.add_parser("check", help="检查配置状态")

    # build
    p = subparsers.add_parser("build", help="构建知识库")
    p.add_argument("--force-rebuild", action="store_true", help="强制重建")
    p.add_argument("--dir", type=str, default=None, help="指定文档目录 (默认: data/knowledge_base)")

    # ask
    p = subparsers.add_parser("ask", help="RAG 问答")
    p.add_argument("question", type=str, help="问题")
    p.add_argument("--provider", type=str, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--stream", action="store_true", default=True, help="流式输出")
    p.add_argument("--no-stream", action="store_false", dest="stream")

    # organize
    p = subparsers.add_parser("organize", help="AI 文档整理")
    p.add_argument("text", type=str, nargs="?", default="", help="待整理文本")
    p.add_argument("--file", type=str, default=None, help="从文件读取")
    p.add_argument("--provider", type=str, default=None)
    p.add_argument("--model", type=str, default=None)

    # gen-op
    p = subparsers.add_parser("gen-op", help="运营文案生成")
    p.add_argument("requirement", type=str, help="文案需求")
    p.add_argument("--platform", type=str, default="公众号", help="目标平台")
    p.add_argument("--style", type=str, default="专业", help="风格")
    p.add_argument("--provider", type=str, default=None)
    p.add_argument("--model", type=str, default=None)

    # gen-jd
    p = subparsers.add_parser("gen-jd", help="JD 生成")
    p.add_argument("requirement", type=str, help="岗位需求")
    p.add_argument("--provider", type=str, default=None)
    p.add_argument("--model", type=str, default=None)

    # gen-email
    p = subparsers.add_parser("gen-email", help="商务邮件生成")
    p.add_argument("requirement", type=str, help="邮件需求")
    p.add_argument("--email-type", type=str, default="通知公告", help="邮件类型")
    p.add_argument("--provider", type=str, default=None)
    p.add_argument("--model", type=str, default=None)

    # chat
    p = subparsers.add_parser("chat", help="交互式对话")
    p.add_argument("--provider", type=str, default=None)
    p.add_argument("--model", type=str, default=None)

    # demo
    p = subparsers.add_parser("demo", help="运行完整演示")
    p.add_argument("--provider", type=str, default=None)
    p.add_argument("--model", type=str, default=None)

    # test
    subparsers.add_parser("test", help="运行功能自检")

    args = parser.parse_args()

    # 初始化日志
    setup_logger()

    # 路由命令
    commands = {
        "models":    lambda: cmd_models(),
        "check":     lambda: cmd_check(),
        "build":     lambda: cmd_build(args),
        "ask":       lambda: cmd_ask(args),
        "organize":  lambda: cmd_organize(args),
        "gen-op":    lambda: cmd_gen_operation(args),
        "gen-jd":    lambda: cmd_gen_jd(args),
        "gen-email": lambda: cmd_gen_email(args),
        "chat":      lambda: cmd_chat(args),
        "demo":      lambda: cmd_demo(args),
        "test":      lambda: cmd_test(args),
    }

    if args.command in commands:
        commands[args.command]()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
