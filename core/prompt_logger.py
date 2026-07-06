"""
================================================================================
Module 6: Prompt 迭代日志系统 (Prompt Version Control & Logging)
================================================================================
功能:
    - SQLite 持久化存储每一版 Prompt 的完整快照
    - 记录: 版本号、时间戳、Prompt 文本、测试输入、输出、评分
    - 版本 Diff: 对比两个版本的 Prompt 差异
    - 导出报告: JSON / Markdown 格式的优化历程报告
    - 最佳版本查询: 自动找到历史最佳 Prompt

对标JD: "Prompt 调试与优化" "A/B实验设计" "数据驱动的迭代"
面试亮点: 工业级 Prompt 版本管理思路 (类似 MLflow 简化版)

数据库 Schema:
    CREATE TABLE prompt_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        template_name TEXT NOT NULL,
        version TEXT NOT NULL,
        scenario TEXT,
        system_prompt TEXT NOT NULL,
        user_template TEXT,
        test_input TEXT,
        test_output TEXT,
        clarity REAL,
        completeness REAL,
        usability REAL,
        total_score REAL,
        notes TEXT,
        improved_from TEXT,        -- 上一版本
        improvements TEXT,          -- 改进了什么
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        is_best BOOLEAN DEFAULT 0
    );

使用方式:
    >>> from core.prompt_logger import PromptLogger
    >>> logger = PromptLogger()
    >>> logger.log_version(
    ...     template_name="office_v1",
    ...     version="1.0",
    ...     system_prompt="你是一个文档整理助手...",
    ...     test_input="测试文本",
    ...     test_output="输出结果",
    ...     scores={"clarity": 7.5, "completeness": 8.0, "usability": 7.0},
    ...     improvements="初始版本"
    ... )
    >>> history = logger.get_history("office_v1")
    >>> diff = logger.diff("office_v1", "1.0", "2.0")
    >>> logger.export_report("office_v1", "report.md")
================================================================================
"""

import json
import sqlite3
import os
import difflib
from pathlib import Path
from typing import Optional, Any
from datetime import datetime
from dataclasses import dataclass, field

from config.settings import get_settings


# ── 数据库路径 ────────────────────────────────────────────────

def _get_db_path() -> str:
    settings = get_settings()
    db_dir = settings.DATA_DIR / "logs"
    db_dir.mkdir(parents=True, exist_ok=True)
    return str(db_dir / "prompt_versions.db")


# ═══════════════════════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════════════════════

@dataclass
class PromptVersion:
    """单个 Prompt 版本记录。"""
    id: int = 0
    template_name: str = ""
    version: str = ""
    scenario: str = ""
    system_prompt: str = ""
    user_template: str = ""
    test_input: str = ""
    test_output: str = ""
    clarity: float = 0.0
    completeness: float = 0.0
    usability: float = 0.0
    total_score: float = 0.0
    notes: str = ""
    improved_from: str = ""
    improvements: str = ""
    created_at: str = ""
    is_best: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "template_name": self.template_name,
            "version": self.version,
            "scenario": self.scenario,
            "system_prompt": self.system_prompt,
            "user_template": self.user_template,
            "scores": {
                "clarity": self.clarity,
                "completeness": self.completeness,
                "usability": self.usability,
                "total": self.total_score,
            },
            "improved_from": self.improved_from,
            "improvements": self.improvements,
            "created_at": self.created_at,
            "is_best": self.is_best,
        }


# ═══════════════════════════════════════════════════════════════
# Prompt Logger
# ═══════════════════════════════════════════════════════════════

class PromptLogger:
    """
    Prompt 版本管理与迭代日志。

    特点:
        - SQLite 本地存储, 零外部依赖
        - 自动标记最佳版本 (total_score 最高)
        - 支持版本 Diff
        - 支持 Markdown 报告导出
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or _get_db_path()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """初始化数据库表。"""
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prompt_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    template_name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    scenario TEXT DEFAULT '',
                    system_prompt TEXT NOT NULL,
                    user_template TEXT DEFAULT '{input}',
                    test_input TEXT DEFAULT '',
                    test_output TEXT DEFAULT '',
                    clarity REAL DEFAULT 0.0,
                    completeness REAL DEFAULT 0.0,
                    usability REAL DEFAULT 0.0,
                    total_score REAL DEFAULT 0.0,
                    notes TEXT DEFAULT '',
                    improved_from TEXT DEFAULT '',
                    improvements TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_best BOOLEAN DEFAULT 0,
                    UNIQUE(template_name, version)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_template_name
                ON prompt_versions(template_name)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_total_score
                ON prompt_versions(total_score DESC)
            """)
            conn.commit()

    # ── CRUD ──────────────────────────────────────────────────

    def log_version(
        self,
        template_name: str,
        version: str,
        system_prompt: str,
        test_input: str = "",
        test_output: str = "",
        scores: Optional[dict[str, float]] = None,
        scenario: str = "",
        user_template: str = "{input}",
        improved_from: str = "",
        improvements: str = "",
        notes: str = "",
    ) -> int:
        """
        记录一个新版本的 Prompt。

        Args:
            template_name: 模板名称
            version:       版本号 (如 "1.0", "2.1")
            system_prompt: System Prompt 全文
            test_input:    测试输入
            test_output:   LLM 实际输出
            scores:        评分 {"clarity": 8.0, "completeness": 7.5, "usability": 9.0}
            scenario:      场景名
            user_template: 用户输入模板
            improved_from: 基于哪个版本改进
            improvements:  改进说明
            notes:         备注

        Returns:
            新记录的 ID
        """
        if scores is None:
            scores = {}
        clarity = scores.get("clarity", 0.0)
        completeness = scores.get("completeness", 0.0)
        usability = scores.get("usability", 0.0)
        total = round(clarity * 0.3 + completeness * 0.3 + usability * 0.4, 2)

        with self._get_conn() as conn:
            # 插入新记录
            cursor = conn.execute(
                """INSERT OR REPLACE INTO prompt_versions
                   (template_name, version, scenario, system_prompt, user_template,
                    test_input, test_output, clarity, completeness, usability,
                    total_score, notes, improved_from, improvements)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    template_name, version, scenario,
                    system_prompt, user_template,
                    test_input, test_output,
                    clarity, completeness, usability,
                    total, notes, improved_from, improvements,
                ),
            )
            new_id = cursor.lastrowid

            # 更新最佳版本标记
            conn.execute(
                """UPDATE prompt_versions SET is_best = 0
                   WHERE template_name = ?""",
                (template_name,),
            )
            # Use subquery instead of ORDER BY LIMIT in UPDATE (SQLite compat)
            conn.execute(
                """UPDATE prompt_versions SET is_best = 1
                   WHERE id = (
                       SELECT id FROM prompt_versions
                       WHERE template_name = ?
                       ORDER BY total_score DESC, created_at DESC
                       LIMIT 1
                   )""",
                (template_name,),
            )
            conn.commit()

        return new_id or 0

    def get_version(
        self,
        template_name: str,
        version: str,
    ) -> Optional[PromptVersion]:
        """获取指定版本。"""
        with self._get_conn() as conn:
            row = conn.execute(
                """SELECT * FROM prompt_versions
                   WHERE template_name = ? AND version = ?""",
                (template_name, version),
            ).fetchone()
            if row:
                return self._row_to_version(row)
        return None

    def get_best(self, template_name: str) -> Optional[PromptVersion]:
        """获取模板的最佳版本。"""
        with self._get_conn() as conn:
            row = conn.execute(
                """SELECT * FROM prompt_versions
                   WHERE template_name = ? AND is_best = 1
                   LIMIT 1""",
                (template_name,),
            ).fetchone()
            if row:
                return self._row_to_version(row)
        return None

    def get_history(self, template_name: str) -> list[PromptVersion]:
        """获取模板的所有历史版本（按时间倒序）。"""
        with self._get_conn() as conn:
            rows = conn.execute(
                """SELECT * FROM prompt_versions
                   WHERE template_name = ?
                   ORDER BY created_at DESC""",
                (template_name,),
            ).fetchall()
            return [self._row_to_version(r) for r in rows]

    def list_templates(self) -> list[str]:
        """列出所有有记录的模板名。"""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT template_name FROM prompt_versions"
            ).fetchall()
            return [r["template_name"] for r in rows]

    def _row_to_version(self, row) -> PromptVersion:
        return PromptVersion(
            id=row["id"],
            template_name=row["template_name"],
            version=row["version"],
            scenario=row["scenario"],
            system_prompt=row["system_prompt"],
            user_template=row["user_template"],
            test_input=row["test_input"],
            test_output=row["test_output"],
            clarity=row["clarity"],
            completeness=row["completeness"],
            usability=row["usability"],
            total_score=row["total_score"],
            notes=row["notes"],
            improved_from=row["improved_from"],
            improvements=row["improvements"],
            created_at=row["created_at"],
            is_best=bool(row["is_best"]),
        )

    # ── Diff ──────────────────────────────────────────────────

    def diff(
        self,
        template_name: str,
        version_a: str,
        version_b: str,
    ) -> str:
        """
        对比两个版本的 Prompt 差异 (unified diff 格式)。

        Returns:
            Diff 文本
        """
        v_a = self.get_version(template_name, version_a)
        v_b = self.get_version(template_name, version_b)

        if not v_a or not v_b:
            return "Error: Version not found"

        diff_lines = difflib.unified_diff(
            v_a.system_prompt.splitlines(keepends=True),
            v_b.system_prompt.splitlines(keepends=True),
            fromfile=f"{template_name} v{version_a}",
            tofile=f"{template_name} v{version_b}",
            lineterm="",
        )
        return "".join(diff_lines)

    # ── 报告导出 ──────────────────────────────────────────────

    def export_report(
        self,
        template_name: str,
        output_path: Optional[str] = None,
        fmt: str = "markdown",
    ) -> str:
        """
        导出模板的优化历程报告。

        Args:
            template_name: 模板名称
            output_path:   输出文件路径 (可选, 不传则仅返回字符串)
            fmt:          输出格式 ("markdown" 或 "json")

        Returns:
            报告内容字符串
        """
        history = self.get_history(template_name)
        if not history:
            return f"No history for '{template_name}'"

        if fmt == "json":
            report = json.dumps(
                [v.to_dict() for v in history],
                ensure_ascii=False,
                indent=2,
            )
        else:
            # Markdown 报告
            lines = [
                f"# Prompt 优化历程报告: {template_name}",
                "",
                f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"版本总数: {len(history)}",
                "",
                "---",
                "",
                "## 版本演进概览",
                "",
                "| 版本 | 时间 | 总分 | 清晰度 | 完整性 | 可用性 | 改进点 |",
                "|------|------|------|--------|--------|--------|--------|",
            ]

            for v in sorted(history, key=lambda x: x.version):
                best_mark = " ⭐" if v.is_best else ""
                lines.append(
                    f"| v{v.version}{best_mark} | {v.created_at[:16]} | "
                    f"{v.total_score:.1f} | {v.clarity:.1f} | "
                    f"{v.completeness:.1f} | {v.usability:.1f} | "
                    f"{v.improvements[:30]} |"
                )

            lines.extend([
                "",
                "---",
                "",
                "## 评分趋势",
                "",
            ])

            # 简单的 ASCII 趋势图
            scores = [v.total_score for v in sorted(history, key=lambda x: x.version)]
            lines.append("```")
            max_score = max(scores) if scores else 10
            for v in sorted(history, key=lambda x: x.version):
                bar_len = int(v.total_score / max_score * 40) if max_score > 0 else 0
                bar = "█" * bar_len
                lines.append(f"  v{v.version:5s} |{bar:<40s}| {v.total_score:.1f}")
            lines.append("```")

            lines.extend([
                "",
                "---",
                "",
                "## 各版本详情",
                "",
            ])

            for v in sorted(history, key=lambda x: x.version):
                best_badge = " **[BEST]**" if v.is_best else ""
                lines.extend([
                    f"### v{v.version}{best_badge}",
                    "",
                    f"- **时间**: {v.created_at}",
                    f"- **场景**: {v.scenario or 'N/A'}",
                    f"- **评分**: C={v.clarity:.1f} M={v.completeness:.1f} U={v.usability:.1f} → Total={v.total_score:.1f}",
                    f"- **基于**: {v.improved_from or '初始版本'}",
                    f"- **改进**: {v.improvements or 'N/A'}",
                    "",
                    "<details>",
                    "<summary>查看 Prompt 全文</summary>",
                    "",
                    "```text",
                    v.system_prompt,
                    "```",
                    "",
                    "</details>",
                    "",
                ])

            report = "\n".join(lines)

        if output_path:
            Path(output_path).write_text(report, encoding="utf-8")

        return report

    # ── 统计 ──────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """获取全局统计信息。"""
        with self._get_conn() as conn:
            total_versions = conn.execute(
                "SELECT COUNT(*) FROM prompt_versions"
            ).fetchone()[0]
            total_templates = conn.execute(
                "SELECT COUNT(DISTINCT template_name) FROM prompt_versions"
            ).fetchone()[0]
            avg_scores = conn.execute(
                """SELECT template_name,
                           AVG(total_score) as avg_score,
                           MAX(total_score) as best_score,
                           COUNT(*) as versions
                    FROM prompt_versions
                    GROUP BY template_name
                    ORDER BY best_score DESC"""
            ).fetchall()

        return {
            "total_versions": total_versions,
            "total_templates": total_templates,
            "by_template": [
                {
                    "template_name": r["template_name"],
                    "avg_score": round(r["avg_score"], 1),
                    "best_score": round(r["best_score"], 1),
                    "versions": r["versions"],
                }
                for r in avg_scores
            ],
        }


# ── 便捷函数 ─────────────────────────────────────────────────

def log_prompt(
    template_name: str,
    version: str,
    system_prompt: str,
    scores: dict[str, float],
    **kwargs,
) -> int:
    """快速记录 Prompt 版本。"""
    logger = PromptLogger()
    return logger.log_version(
        template_name=template_name,
        version=version,
        system_prompt=system_prompt,
        scores=scores,
        **kwargs,
    )
