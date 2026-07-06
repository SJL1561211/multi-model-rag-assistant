"""
================================================================================
全局配置管理模块 (Enhanced Security Edition)
================================================================================
功能:
    - 5 大模型提供商 (OpenAI / 智谱 / 千问 / DeepSeek / 豆包) 配置路由
    - API Key 安全检测 (占位符/弱密钥/泄露风险扫描)
    - 配置导出与诊断
    - 类型安全的配置访问

安全特性:
    - Key Masking: 打印日志时自动脱敏 (sk-abc...xyz)
    - 占位符检测: 拒绝 your- / sk-your- 等示例 Key
    - 配置审计: 一键导出当前配置状态 (不含密钥明文)

设计模式: 单例模式 + 配置集中化
================================================================================
"""

import os
import re
from pathlib import Path
from typing import Literal, Optional, Any

from dotenv import load_dotenv

# ── 项目根目录 ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# 加载 .env, 系统环境变量优先
if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=False)

# ── 类型别名 ─────────────────────────────────────────────────
ProviderType = Literal["openai", "zhipu", "qwen", "deepseek", "doubao", "local"]


# ── 各 Provider 元配置 ───────────────────────────────────────
PROVIDER_CONFIG: dict[str, dict[str, Optional[str]]] = {
    "openai": {
        "default_model": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "default_base_url": "https://api.openai.com/v1",
        "website": "https://platform.openai.com/api-keys",
        "docs": "https://platform.openai.com/docs",
    },
    "zhipu": {
        "default_model": "glm-4-flash",
        "api_key_env": "ZHIPU_API_KEY",
        "base_url_env": None,
        "default_base_url": "https://open.bigmodel.cn/api/paas/v4",
        "website": "https://open.bigmodel.cn/usercenter/apikeys",
        "docs": "https://open.bigmodel.cn/dev/api",
    },
    "qwen": {
        "default_model": "qwen-turbo",
        "api_key_env": "QWEN_API_KEY",
        "base_url_env": None,
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "website": "https://dashscope.console.aliyun.com/apiKey",
        "docs": "https://help.aliyun.com/zh/dashscope/developer-reference/api-details",
    },
    "deepseek": {
        "default_model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "default_base_url": "https://api.deepseek.com/v1",
        "website": "https://platform.deepseek.com/api_keys",
        "docs": "https://platform.deepseek.com/api-docs",
    },
    "doubao": {
        "default_model": "doubao-1.5-pro-32k",
        "api_key_env": "DOUBAO_API_KEY",
        "base_url_env": "DOUBAO_BASE_URL",
        "default_base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "website": "https://console.volcengine.com/ark/region:ark+cn-beijing/apiKey",
        "docs": "https://www.volcengine.com/docs/82379",
    },
    "local": {
        "default_model": "local-base",
        "api_key_env": None,
        "base_url_env": None,
        "default_base_url": "",
        "website": "",
        "docs": "",
    },
}


# ── 安全工具函数 ─────────────────────────────────────────────

def mask_key(key: str, visible_chars: int = 6) -> str:
    """
    API Key 脱敏: sk-abc...xyz

    Args:
        key:           原始 API Key
        visible_chars: 两端可见字符数

    Returns:
        脱敏后的字符串
    """
    if not key:
        return "(未配置)"
    if len(key) <= visible_chars * 2:
        return "*" * len(key)
    return f"{key[:visible_chars]}...{key[-visible_chars:]}"


def is_placeholder_key(key: str) -> bool:
    """
    检测是否为占位符 Key (示例/假密钥)。

    规则:
        - 包含 your- / sk-your- / xxx / placeholder / changeme / test
        - 长度 < 20 字符
        - 全是相同字符
    """
    if not key:
        return True
    key_lower = key.lower().strip()
    suspicious = [
        "your-", "sk-your-", "xxx", "placeholder",
        "changeme", "your-", "填入", "测试",
    ]
    for pattern in suspicious:
        if pattern in key_lower:
            return True
    if len(key) < 20:
        return True
    if len(set(key)) <= 3:  # 全相同字符
        return True
    return False


class Settings:
    """
    全局配置单例 (安全增强版)。

    使用方式:
        >>> from config import get_settings
        >>> cfg = get_settings()
        >>> cfg.get_api_key("deepseek")
        >>> print(cfg.diagnose())         # 配置诊断
        >>> print(cfg.export_config())    # 导出配置 (不含密钥)
    """

    def __init__(self) -> None:
        # ── 路径 ──
        self.PROJECT_ROOT: Path = PROJECT_ROOT
        self.DATA_DIR: Path = PROJECT_ROOT / "data"
        self.KNOWLEDGE_BASE_DIR: Path = self.DATA_DIR / "knowledge_base"
        raw_path = os.getenv("VECTOR_STORE_PATH", "data/vector_store")
        # 如果是相对路径，转为相对于项目根目录的绝对路径
        p = Path(raw_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        self.VECTOR_STORE_PATH: str = str(p)

        # ── 默认模型 ──
        raw_provider = os.getenv("DEFAULT_PROVIDER", "deepseek")
        if raw_provider not in PROVIDER_CONFIG:
            print(f"[WARN] 未知 DEFAULT_PROVIDER='{raw_provider}'，回退到 deepseek")
            raw_provider = "deepseek"
        self.DEFAULT_PROVIDER: ProviderType = raw_provider  # type: ignore[assignment]

        default_model = PROVIDER_CONFIG.get(self.DEFAULT_PROVIDER, {})["default_model"] or "deepseek-chat"
        self.DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", default_model)

        # ── Embedding ──
        raw_emb_provider = os.getenv("EMBEDDING_PROVIDER", self.DEFAULT_PROVIDER)
        if raw_emb_provider not in PROVIDER_CONFIG:
            raw_emb_provider = self.DEFAULT_PROVIDER
        self.EMBEDDING_PROVIDER: ProviderType = raw_emb_provider  # type: ignore[assignment]
        self.EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

        # ── API Keys ──
        self.OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
        self.OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.ZHIPU_API_KEY: str = os.getenv("ZHIPU_API_KEY", "")
        self.QWEN_API_KEY: str = os.getenv("QWEN_API_KEY", "")
        self.DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
        self.DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        self.DOUBAO_API_KEY: str = os.getenv("DOUBAO_API_KEY", "")
        self.DOUBAO_BASE_URL: str = os.getenv("DOUBAO_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")

        # ── 分块参数 ──
        self.CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
        self.CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

        # ── 检索参数 ──
        self.RETRIEVAL_K: int = int(os.getenv("RETRIEVAL_K", "4"))
        self.SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))

        # ── API 调用参数 ──
        self.API_TIMEOUT: int = int(os.getenv("API_TIMEOUT", "60"))
        self.API_MAX_RETRIES: int = int(os.getenv("API_MAX_RETRIES", "3"))
        self.API_RETRY_DELAY: float = float(os.getenv("API_RETRY_DELAY", "1.0"))

        # ── 日志 ──
        self.LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # ── API Key 管理 ──────────────────────────────────────────

    def get_api_key(self, provider: ProviderType) -> str:
        """获取指定 provider 的 API Key。"""
        key_map: dict[str, str] = {
            "openai": self.OPENAI_API_KEY,
            "zhipu": self.ZHIPU_API_KEY,
            "qwen": self.QWEN_API_KEY,
            "deepseek": self.DEEPSEEK_API_KEY,
            "doubao": self.DOUBAO_API_KEY,
        }
        return key_map.get(provider, "")

    def get_base_url(self, provider: ProviderType) -> str:
        """获取指定 provider 的 Base URL。"""
        cfg = PROVIDER_CONFIG.get(provider, {})
        env_key = cfg.get("base_url_env")
        if env_key:
            url = os.getenv(env_key, "")
            if url:
                return url
        return cfg.get("default_base_url", "")

    def get_default_model(self, provider: ProviderType) -> str:
        """获取 provider 的默认模型名。"""
        return PROVIDER_CONFIG.get(provider, {}).get("default_model", "gpt-4o-mini") or "gpt-4o-mini"

    # ── 安全校验 ──────────────────────────────────────────────

    def validate_provider(self, provider: ProviderType) -> bool:
        """
        校验 provider 的 API Key 是否有效。

        检查项:
            1. Provider 是否支持
            2. Key 是否非空 (local 免 Key)
            3. Key 是否为占位符 (安全检测)
        """
        # local 模式不需要 API Key
        if provider == "local":
            return True

        if provider not in PROVIDER_CONFIG:
            return False
        key = self.get_api_key(provider)
        if not key:
            return False
        if is_placeholder_key(key):
            return False
        return True

    def validate(self) -> bool:
        """校验默认 provider。"""
        return self.validate_provider(self.DEFAULT_PROVIDER)

    def check_key_health(self, provider: Optional[ProviderType] = None) -> dict[str, Any]:
        """
        API Key 健康检查。

        Returns:
            {
                "valid": bool,
                "masked_key": str,
                "length": int,
                "is_placeholder": bool,
                "issues": list[str]
            }
        """
        if provider is None:
            provider = self.DEFAULT_PROVIDER
        key = self.get_api_key(provider) if provider in PROVIDER_CONFIG else ""
        issues = []

        if not key:
            issues.append("Key 未配置 (空值)")
        elif is_placeholder_key(key):
            issues.append("Key 疑似占位符 (your- / xxx / placeholder)")
        if len(key) < 20 and key:
            issues.append(f"Key 长度过短 ({len(key)} 字符)")

        return {
            "valid": self.validate_provider(provider),
            "masked_key": mask_key(key),
            "length": len(key),
            "is_placeholder": is_placeholder_key(key),
            "issues": issues,
        }

    def list_configured_providers(self) -> list[str]:
        """列出所有已配置有效 Key 的 provider。"""
        return [p for p in PROVIDER_CONFIG if self.validate_provider(p)]  # type: ignore[misc]

    @property
    def all_providers(self) -> list[str]:
        return list(PROVIDER_CONFIG.keys())

    # ── 诊断 & 导出 ───────────────────────────────────────────

    def diagnose(self) -> str:
        """
        配置诊断报告 (文本格式, 不含密钥明文)。

        用于: python main.py check
        """
        lines = [
            "=" * 55,
            "   Multi-Model RAG Assistant - Configuration Diagnosis",
            "=" * 55,
            "",
            f"  Default Provider : {self.DEFAULT_PROVIDER}",
            f"  Default Model    : {self.DEFAULT_MODEL}",
            f"  Embedding        : {self.EMBEDDING_PROVIDER} / {self.EMBEDDING_MODEL}",
            f"  Chunk Config     : size={self.CHUNK_SIZE}, overlap={self.CHUNK_OVERLAP}",
            f"  Retrieval Config : top_k={self.RETRIEVAL_K}, threshold={self.SIMILARITY_THRESHOLD}",
            f"  API Config       : timeout={self.API_TIMEOUT}s, retries={self.API_MAX_RETRIES}",
            "",
            "  ── Provider Status ──",
            "",
        ]

        for p in self.all_providers:
            cfg = PROVIDER_CONFIG[p]
            health = self.check_key_health(p)  # type: ignore[arg-type]
            status = "[OK] Configured" if health["valid"] else "[--] Not Configured"
            lines.append(f"  {status:22s} | {p:10s} | {health['masked_key']}")
            if health["issues"]:
                for issue in health["issues"]:
                    lines.append(f"    {'':22s} | {'':10s} | [WARN] {issue}")
            lines.append(f"    {'':22s} | {'':10s} | Default Model: {cfg['default_model']}")
            lines.append(f"    {'':22s} | {'':10s} | Get Key: {cfg['website']}")

        lines.extend([
            "",
            f"  Knowledge Base  : {self.VECTOR_STORE_PATH}",
            f"  Documents Dir   : {self.KNOWLEDGE_BASE_DIR}",
            "",
            "=" * 55,
        ])
        return "\n".join(lines)

    def export_config(self, safe: bool = True) -> dict[str, Any]:
        """
        导出配置为字典 (safe=True 时密钥仅显示脱敏版本)。

        用于: 调试 / issue 报告
        """
        data: dict[str, Any] = {
            "project_root": str(self.PROJECT_ROOT),
            "default_provider": self.DEFAULT_PROVIDER,
            "default_model": self.DEFAULT_MODEL,
            "embedding_provider": self.EMBEDDING_PROVIDER,
            "embedding_model": self.EMBEDDING_MODEL,
            "chunk_size": self.CHUNK_SIZE,
            "chunk_overlap": self.CHUNK_OVERLAP,
            "retrieval_k": self.RETRIEVAL_K,
            "similarity_threshold": self.SIMILARITY_THRESHOLD,
            "api_timeout": self.API_TIMEOUT,
            "api_max_retries": self.API_MAX_RETRIES,
            "providers": {},
        }
        for p in self.all_providers:
            if safe:
                data["providers"][p] = self.check_key_health(p)  # type: ignore[arg-type]
            else:
                data["providers"][p] = {
                    "valid": self.validate_provider(p),  # type: ignore[arg-type]
                    "api_key": self.get_api_key(p),  # type: ignore[arg-type]
                    "base_url": self.get_base_url(p),  # type: ignore[arg-type]
                }
        return data

    @property
    def provider_info(self) -> dict:
        """当前默认 provider 摘要。"""
        return {
            "provider": self.DEFAULT_PROVIDER,
            "model": self.DEFAULT_MODEL,
            "base_url": self.get_base_url(self.DEFAULT_PROVIDER),
            "configured": self.validate(),
        }


# ── 全局单例 ─────────────────────────────────────────────────
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取全局配置单例。"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
