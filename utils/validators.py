"""
================================================================================
输入校验模块
对文件路径、文本输入、模型参数等进行安全校验
================================================================================
"""

import os
import re
from pathlib import Path
from typing import Optional

from config.settings import PROVIDER_CONFIG


def validate_file_path(file_path: str) -> tuple[bool, str]:
    """
    校验文件路径是否有效。

    Args:
        file_path: 待校验的文件路径

    Returns:
        (是否有效, 错误信息)
    """
    path = Path(file_path)
    if not path.exists():
        return False, f"文件不存在: {file_path}"
    if not path.is_file():
        return False, f"路径不是有效文件: {file_path}"

    # 检查文件大小 (限制 50MB)
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > 50:
            return False, f"文件过大 ({size_mb:.1f}MB)，限制 50MB"
    except OSError as e:
        return False, f"无法读取文件: {e}"

    return True, ""


def validate_text_input(
    text: str,
    min_length: int = 1,
    max_length: int = 50000,
) -> tuple[bool, str]:
    """
    校验文本输入。

    Returns:
        (是否有效, 错误信息)
    """
    if not text or not text.strip():
        return False, "输入文本不能为空"

    text = text.strip()
    if len(text) < min_length:
        return False, f"输入文本过短 (最少 {min_length} 字符)"
    if len(text) > max_length:
        return False, f"输入文本过长 ({len(text)} 字符)，限制 {max_length}"
    return True, ""


def validate_model_params(
    temperature: float = 0.1,
    max_tokens: int = 2048,
    top_p: float = 1.0,
) -> tuple[bool, str]:
    """
    校验模型调用参数。

    Returns:
        (是否有效, 错误信息)
    """
    if not 0.0 <= temperature <= 2.0:
        return False, f"temperature 必须在 [0.0, 2.0] 之间, 当前: {temperature}"
    if not 1 <= max_tokens <= 128000:
        return False, f"max_tokens 必须在 [1, 128000] 之间, 当前: {max_tokens}"
    if not 0.0 <= top_p <= 1.0:
        return False, f"top_p 必须在 [0.0, 1.0] 之间, 当前: {top_p}"
    return True, ""


def validate_api_config(provider: str) -> tuple[bool, str]:
    """
    校验 API 配置是否完整。

    Returns:
        (是否有效, 错误信息)
    """
    if provider not in PROVIDER_CONFIG:
        available = list(PROVIDER_CONFIG.keys())
        return False, f"不支持的 provider '{provider}'，可选: {available}"

    from config.settings import get_settings
    settings = get_settings()
    if not settings.validate_provider(provider):  # type: ignore[arg-type]
        return False, (
            f"Provider '{provider}' 的 API Key 未配置。"
            f"请在 .env 文件中设置 {PROVIDER_CONFIG[provider]['api_key_env']}"
        )

    return True, ""


def sanitize_text(text: str) -> str:
    """
    清理文本中的特殊字符，防止注入。

    Args:
        text: 原始文本

    Returns:
        清理后的文本
    """
    # 移除控制字符（保留换行和制表符）
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    # 统一换行符
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    # 移除多余空行
    text = re.sub(r'\n{4,}', '\n\n\n', text)
    return text.strip()
