"""
================================================================================
日志管理模块
统一的日志配置，支持控制台 + 文件双输出
================================================================================
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional

from config.settings import get_settings

_LOG_FORMAT = (
    "[%(asctime)s] [%(levelname)-7s] [%(name)s] %(message)s"
)
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_logger_initialized: bool = False


def setup_logger(
    name: str = "rag_assistant",
    level: Optional[int] = None,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    初始化日志系统。

    Args:
        name:     日志名称
        level:    日志级别，默认从配置读取
        log_file: 日志文件路径，None 则只输出到控制台

    Returns:
        配置好的 Logger 实例
    """
    global _logger_initialized

    if level is None:
        settings = get_settings()
        level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加 handler
    if _logger_initialized and logger.handlers:
        return logger

    # 清除已有 handlers
    logger.handlers.clear()

    # ── 控制台 Handler ───────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(_LOG_FORMAT, _LOG_DATE_FORMAT)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # ── 文件 Handler (可选) ──────────────────────────────────
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(_LOG_FORMAT, _LOG_DATE_FORMAT)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    _logger_initialized = True
    return logger


def get_logger(name: str = "rag_assistant") -> logging.Logger:
    """获取已有的 Logger，若未初始化则自动初始化。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger
