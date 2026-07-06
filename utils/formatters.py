"""
================================================================================
统一格式化模块
提供 API 响应、文档上下文、终端输出的标准化格式化工具
================================================================================
"""

import json
import os
import sys
import io
import time
from typing import Any, Optional
from dataclasses import dataclass, field

from langchain_core.documents import Document

# ── Windows 编码修复 ────────────────────────────────────────
if sys.platform == "win32":
    if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding != "utf-8":
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
        except Exception:
            pass
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# ── Rich 导入 ─────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.table import Table
    from rich.markdown import Markdown
    from rich.panel import Panel
    _RICH = True
    # Windows 下使用 force_terminal=True 避免 legacy Windows renderer 的 GBK 问题
    _console = Console(force_terminal=True) if sys.platform == "win32" else Console()
except ImportError:
    _RICH = False
    _console = None


# ═══════════════════════════════════════════════════════════════
# 统一响应模型
# ═══════════════════════════════════════════════════════════════

@dataclass
class UnifiedResponse:
    """
    所有模型调用返回的统一数据结构。

    Attributes:
        success:      调用是否成功
        content:      返回的文本内容
        model:        使用的模型名
        provider:     使用的提供商
        tokens_used:  消耗的 token 数 (估算)
        latency_ms:   响应延迟 (毫秒)
        error:        错误信息 (仅 success=False 时)
        metadata:     额外元数据
    """
    success: bool
    content: str
    model: str = ""
    provider: str = ""
    tokens_used: int = 0
    latency_ms: float = 0.0
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转为字典，方便 JSON 序列化。"""
        return {
            "success": self.success,
            "content": self.content,
            "model": self.model,
            "provider": self.provider,
            "tokens_used": self.tokens_used,
            "latency_ms": round(self.latency_ms, 2),
            "error": self.error,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        """转为 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════════════
# 文档上下文格式化
# ═══════════════════════════════════════════════════════════════

def format_document_context(
    docs: list[Document],
    max_length: int = 3000,
    show_scores: bool = False,
) -> str:
    """
    将检索到的文档列表格式化为 LLM 上下文。

    Args:
        docs:       检索到的文档列表
        max_length: 上下文最大字符数
        show_scores: 是否显示相似度分数

    Returns:
        格式化后的上下文字符串
    """
    if not docs:
        return "（未检索到相关文档）"

    parts: list[str] = []
    total_len = 0

    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "未知来源")
        page = doc.metadata.get("page", "")
        score = doc.metadata.get("score", None)

        header = f"【文档{i}】"
        if page:
            header += f" 第{page}页"
        header += f" 来源: {source}"

        if show_scores and score is not None:
            header += f" (相关度: {score:.3f})"

        content = doc.page_content.strip()
        entry = f"{header}\n{content}"

        # 控制上下文长度
        if total_len + len(entry) > max_length:
            remaining = max_length - total_len
            if remaining > 200:
                entry = entry[:remaining] + "\n...(已截断)"
                parts.append(entry)
            break

        parts.append(entry)
        total_len += len(entry)

    return "\n\n---\n\n".join(parts)


def format_stream_chunk(chunk: Any) -> str:
    """标准化流式输出块的提取。"""
    if hasattr(chunk, "content"):
        return chunk.content
    return str(chunk)


def format_error_message(
    error: Exception,
    context: str = "",
    include_traceback: bool = False,
) -> str:
    """标准化错误消息格式。"""
    parts = [f"[错误类型] {type(error).__name__}"]
    if context:
        parts.append(f"[发生位置] {context}")
    parts.append(f"[错误信息] {str(error)}")

    if include_traceback:
        import traceback
        parts.append(f"[堆栈追踪]\n{traceback.format_exc()}")

    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════
# 终端美化输出
# ═══════════════════════════════════════════════════════════════

def print_markdown(text: str) -> None:
    """以 Markdown 格式渲染输出。"""
    if _RICH and _console:
        _console.print(Markdown(text))
    else:
        print(text)


def print_table(
    title: str,
    columns: list[str],
    rows: list[list[str]],
) -> None:
    """打印格式化表格。"""
    if _RICH and _console:
        table = Table(title=title)
        for col in columns:
            table.add_column(col, style="cyan")
        for row in rows:
            table.add_row(*[str(c) for c in row])
        _console.print(table)
    else:
        print(f"\n{title}")
        print(" | ".join(columns))
        print("-" * (len(title) + 20))
        for row in rows:
            print(" | ".join(str(c) for c in row))


def print_status(
    status: str,
    message: str,
) -> None:
    """打印带颜色标记的状态信息。"""
    symbols = {
        "success": ("✓", "green"),
        "error":   ("✗", "red"),
        "info":    ("→", "cyan"),
        "warn":    ("!", "yellow"),
        "model":   ("🤖", "blue"),
    }
    symbol, color = symbols.get(status, ("•", "white"))

    if _RICH and _console:
        _console.print(f"[{color}]{symbol}[/{color}] {message}")
    else:
        print(f"[{symbol}] {message}")
