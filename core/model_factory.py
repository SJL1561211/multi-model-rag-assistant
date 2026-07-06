"""
================================================================================
模块1: 多模型统一调用框架 (Multi-Model Unified Framework)
================================================================================
功能:
    - 5 大模型统一封装: GPT / 智谱GLM / 通义千问 / DeepSeek / 豆包
    - 工厂模式 + 适配器模式，一键切换模型
    - 统一返回格式 (UnifiedResponse)
    - API Key 路由、超时控制、指数退避重试 (tenacity)
    - 同步 / 流式 / 异步 三种调用方式
    - Token 用量估算

支持 Provider:
    - openai    : GPT-4o, GPT-4o-mini, GPT-4-turbo
    - zhipu     : GLM-4-Plus, GLM-4-Flash, GLM-4-Air
    - qwen      : Qwen-Max, Qwen-Plus, Qwen-Turbo
    - deepseek  : DeepSeek-Chat, DeepSeek-Reasoner
    - doubao    : 豆包 Pro/Lite (火山引擎)

设计模式:
    - 工厂模式: ModelFactory.create() 根据 provider 创建不同实例
    - 适配器模式: 所有 provider 统一适配为 OpenAI-compatible 协议
    - 策略模式: 调用策略 (invoke/stream/async) 可插拔

面试要点:
    - 为什么用工厂模式而不是 if-else? 扩展性+开闭原则
    - 重试策略: tenacity 指数退避, 避免雪崩
    - OpenAI-compatible 协议: 行业标准, 降低适配成本
================================================================================
"""

import time
import logging
from typing import Optional, Iterator, AsyncIterator, Any

from openai import OpenAI, APIError, APITimeoutError, RateLimitError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from config.settings import Settings, ProviderType, get_settings
from utils.formatters import UnifiedResponse, format_stream_chunk
from utils.validators import validate_model_params
from utils.logger import get_logger

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# 重试配置
# ═══════════════════════════════════════════════════════════════

def _build_retry_decorator(settings: Settings):
    """构建 tenacity 重试装饰器。"""
    return retry(
        stop=stop_after_attempt(settings.API_MAX_RETRIES),
        wait=wait_exponential(
            multiplier=settings.API_RETRY_DELAY,
            min=1,
            max=30,
        ),
        retry=retry_if_exception_type((
            APITimeoutError,
            RateLimitError,
            ConnectionError,
            TimeoutError,
        )),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )


# ═══════════════════════════════════════════════════════════════
# 模型工厂
# ═══════════════════════════════════════════════════════════════

class ModelFactory:
    """
    多模型统一工厂类。

    使用方式:
        >>> factory = ModelFactory()
        >>> response = factory.invoke("你好", provider="deepseek")
        >>> print(response.content)
    """

    # 所有 provider 统一走 OpenAI-compatible 协议
    # 智谱/千问/DeepSeek/豆包 都提供兼容 /chat/completions 的端点

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._clients: dict[str, OpenAI] = {}     # 原始 SDK 客户端缓存
        self._langchain_models: dict[str, BaseChatModel] = {}  # LangChain 模型缓存

    # ── 获取原始 OpenAI Client ────────────────────────────────

    def get_client(self, provider: Optional[ProviderType] = None) -> OpenAI:
        """
        获取指定 provider 的 OpenAI-compatible 客户端。

        所有 provider (包括 智谱/千问/DeepSeek/豆包) 都使用 OpenAI SDK,
        仅 base_url 和 api_key 不同。
        """
        if provider is None:
            provider = self.settings.DEFAULT_PROVIDER

        if provider not in self._clients:
            api_key = self.settings.get_api_key(provider)
            base_url = self.settings.get_base_url(provider)

            if not api_key:
                raise ValueError(
                    f"Provider '{provider}' 的 API Key 未配置。"
                    f"请在 .env 文件中设置相应的 API Key。"
                )

            self._clients[provider] = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=self.settings.API_TIMEOUT,
                max_retries=0,  # 我们自己管理重试
            )
            logger.info(f"已创建 {provider} 客户端 (base_url={base_url})")

        return self._clients[provider]

    # ── 获取 LangChain ChatModel ─────────────────────────────

    def get_langchain_model(
        self,
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        streaming: bool = False,
    ) -> BaseChatModel:
        """
        获取 LangChain 兼容的 ChatModel 实例。
        用于接入 LangChain Chain / RAG Pipeline。
        """
        if provider is None:
            provider = self.settings.DEFAULT_PROVIDER
        if model is None:
            model = self.settings.get_default_model(provider)

        # 校验参数
        valid, err_msg = validate_model_params(temperature, max_tokens)
        if not valid:
            raise ValueError(f"模型参数无效: {err_msg}")

        cache_key = f"{provider}:{model}:{temperature}:{max_tokens}"
        if cache_key not in self._langchain_models:
            api_key = self.settings.get_api_key(provider)
            base_url = self.settings.get_base_url(provider)

            self._langchain_models[cache_key] = ChatOpenAI(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                streaming=streaming,
                openai_api_key=api_key,
                base_url=base_url,
                request_timeout=self.settings.API_TIMEOUT,
                max_retries=self.settings.API_MAX_RETRIES,
            )

        return self._langchain_models[cache_key]

    # ── 同步调用 ─────────────────────────────────────────────

    def invoke(
        self,
        prompt: str,
        system_prompt: str = "",
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> UnifiedResponse:
        """
        同步调用 LLM，返回统一响应格式。

        Args:
            prompt:        用户输入的提示词
            system_prompt: 系统角色设定
            provider:      模型提供商 (openai/zhipu/qwen/deepseek/doubao)
            model:         具体模型名，默认使用各 provider 推荐模型
            temperature:   生成温度 [0.0, 2.0]
            max_tokens:    最大输出 token 数
            top_p:         nucleus sampling 参数

        Returns:
            UnifiedResponse 统一响应对象

        Raises:
            ValueError:     参数无效 / API Key 未配置
            ConnectionError: 网络连接失败 (重试后)
            APIError:        API 返回错误 (重试后)

        Example:
            >>> factory = ModelFactory()
            >>> resp = factory.invoke("你好，介绍一下你自己")
            >>> print(resp.content)
        """
        # 参数校验
        if provider is None:
            provider = self.settings.DEFAULT_PROVIDER
        if model is None:
            model = self.settings.get_default_model(provider)
        if not self.settings.validate_provider(provider):
            raise ValueError(f"Provider '{provider}' 未配置有效的 API Key")

        valid, err_msg = validate_model_params(temperature, max_tokens, top_p)
        if not valid:
            raise ValueError(f"参数无效: {err_msg}")

        # 构建消息
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # 执行调用 (带重试)
        @_build_retry_decorator(self.settings)
        def _call():
            client = self.get_client(provider)
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                **kwargs,
            )

        start_time = time.perf_counter()
        try:
            completion = _call()
            latency = (time.perf_counter() - start_time) * 1000

            content = completion.choices[0].message.content or ""
            usage = completion.usage

            return UnifiedResponse(
                success=True,
                content=content,
                model=model,
                provider=provider,
                tokens_used=usage.total_tokens if usage else 0,
                latency_ms=latency,
                metadata={
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "finish_reason": completion.choices[0].finish_reason,
                },
            )

        except Exception as e:
            latency = (time.perf_counter() - start_time) * 1000
            logger.error(f"[{provider}/{model}] 调用失败: {e}")
            return UnifiedResponse(
                success=False,
                content="",
                model=model,
                provider=provider,
                latency_ms=latency,
                error=str(e),
            )

    # ── 流式调用 ─────────────────────────────────────────────

    def stream(
        self,
        prompt: str,
        system_prompt: str = "",
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> Iterator[str]:
        """
        流式调用 LLM，逐块返回生成文本。

        Args:
            同 invoke()

        Yields:
            文本片段 (str)

        Example:
            >>> factory = ModelFactory()
            >>> for chunk in factory.stream("写一首诗"):
            ...     print(chunk, end="", flush=True)
        """
        if provider is None:
            provider = self.settings.DEFAULT_PROVIDER
        if model is None:
            model = self.settings.get_default_model(provider)
        if not self.settings.validate_provider(provider):
            raise ValueError(f"Provider '{provider}' 未配置有效的 API Key")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        @_build_retry_decorator(self.settings)
        def _stream_call():
            client = self.get_client(provider)
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **kwargs,
            )

        try:
            stream_response = _stream_call()
            for chunk in stream_response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"[{provider}/{model}] 流式调用失败: {e}")
            yield f"\n[流式调用异常: {e}]"

    # ── 异步调用 ─────────────────────────────────────────────

    async def ainvoke(
        self,
        prompt: str,
        system_prompt: str = "",
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> UnifiedResponse:
        """
        异步调用 LLM。

        使用方式:
            >>> import asyncio
            >>> resp = asyncio.run(factory.ainvoke("你好"))
        """
        if provider is None:
            provider = self.settings.DEFAULT_PROVIDER
        if model is None:
            model = self.settings.get_default_model(provider)
        if not self.settings.validate_provider(provider):
            raise ValueError(f"Provider '{provider}' 未配置有效的 API Key")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        client = self.get_client(provider)
        start_time = time.perf_counter()

        try:
            completion = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            latency = (time.perf_counter() - start_time) * 1000

            content = completion.choices[0].message.content or ""
            usage = completion.usage

            return UnifiedResponse(
                success=True,
                content=content,
                model=model,
                provider=provider,
                tokens_used=usage.total_tokens if usage else 0,
                latency_ms=latency,
                metadata={
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                },
            )

        except Exception as e:
            latency = (time.perf_counter() - start_time) * 1000
            logger.error(f"[{provider}/{model}] 异步调用失败: {e}")
            return UnifiedResponse(
                success=False,
                content="",
                model=model,
                provider=provider,
                latency_ms=latency,
                error=str(e),
            )

    # ── 批量调用 ─────────────────────────────────────────────

    def batch_invoke(
        self,
        prompts: list[str],
        system_prompt: str = "",
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> list[UnifiedResponse]:
        """
        批量同步调用 (顺序执行，避免并发限流)。

        Args:
            prompts: 提示词列表
            其他参数同 invoke()

        Returns:
            UnifiedResponse 列表，与输入顺序一致
        """
        results: list[UnifiedResponse] = []
        total = len(prompts)

        logger.info(f"开始批量调用: {total} 条")

        for i, prompt in enumerate(prompts, start=1):
            logger.info(f"  [{i}/{total}] 处理中...")
            resp = self.invoke(
                prompt=prompt,
                system_prompt=system_prompt,
                provider=provider,
                model=model,
                **kwargs,
            )
            results.append(resp)

        success_count = sum(1 for r in results if r.success)
        logger.info(f"批量调用完成: {success_count}/{total} 成功")
        return results

    # ── 获取可用模型列表 ─────────────────────────────────────

    @staticmethod
    def list_models() -> dict[str, list[str]]:
        """列出所有 Provider 及其可用模型。"""
        return {
            "openai":   ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
            "zhipu":    ["glm-4-plus", "glm-4", "glm-4-flash", "glm-4-air", "glm-4-long"],
            "qwen":     ["qwen-max", "qwen-plus", "qwen-turbo", "qwen-long"],
            "deepseek": ["deepseek-chat", "deepseek-reasoner"],
            "doubao":   ["doubao-1.5-pro-32k", "doubao-1.5-lite-32k"],
        }

    # ── 统计信息 ─────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """获取工厂运行统计。"""
        return {
            "cached_clients": len(self._clients),
            "cached_langchain_models": len(self._langchain_models),
            "configured_providers": self.settings.list_configured_providers(),
            "default_provider": self.settings.DEFAULT_PROVIDER,
            "default_model": self.settings.DEFAULT_MODEL,
        }


# ── 便捷函数 ─────────────────────────────────────────────────

def quick_invoke(
    prompt: str,
    provider: ProviderType = "deepseek",
    **kwargs: Any,
) -> UnifiedResponse:
    """
    快速调用 (不需要手动创建工厂)。

    Example:
        >>> resp = quick_invoke("你好", provider="deepseek")
    """
    factory = ModelFactory()
    return factory.invoke(prompt, provider=provider, **kwargs)
