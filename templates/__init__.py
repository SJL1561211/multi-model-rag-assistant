"""
Prompt 模板库 — 独立模块，方便管理和扩展
"""

from core.prompt_engine import (
    Scenario,
    PromptTemplate,
    PromptLibrary,
)

__all__ = ["Scenario", "PromptTemplate", "PromptLibrary"]
