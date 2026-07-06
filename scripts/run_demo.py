#!/usr/bin/env python3
"""
Demo Runner Script / 一键演示脚本
用法: python scripts/run_demo.py [demo_type]

demo_type:
  all     - 运行所有演示 (默认)
  models  - 多模型对比
  prompt  - Prompt 工程对比
  rag     - RAG 知识库演示
"""

import sys
import io
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from utils.formatters import print_status

BANNER = """
  ╔══════════════════════════════════════════════════════════╗
  ║     Multi-Model RAG Assistant - Demo Runner              ║
  ╚══════════════════════════════════════════════════════════╝
"""

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAG Assistant Demo Runner")
    parser.add_argument("demo", nargs="?", default="all",
                        choices=["all", "models", "prompt", "rag"],
                        help="Which demo to run")
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    print(BANNER)

    settings = get_settings()
    if not settings.validate():
        print_status("error", "请在 .env 中配置 API Key")
        sys.exit(1)

    print_status("info", f"Provider: {settings.DEFAULT_PROVIDER} / {settings.DEFAULT_MODEL}")

    if args.demo in ("all", "models"):
        print("\n" + "=" * 60)
        print("  [1/3] Multi-Model Comparison")
        print("=" * 60)
        from tests.test_model_compare import run_compare
        run_compare()

    if args.demo in ("all", "prompt"):
        print("\n" + "=" * 60)
        print("  [2/3] Prompt Engineering Comparison")
        print("=" * 60)
        from tests.test_prompt_compare import run_compare
        run_compare()

    if args.demo in ("all", "rag"):
        print("\n" + "=" * 60)
        print("  [3/3] RAG Knowledge Base Demo")
        print("=" * 60)
        from tests.test_rag_demo import run_rag_demo
        run_rag_demo()

    print("\n" + "=" * 60)
    print_status("success", "All demos completed!")
