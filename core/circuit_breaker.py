"""
================================================================================
Module 7: 容错与熔断机制 (Circuit Breaker & Fault Tolerance)
================================================================================
功能:
    - 熔断器模式: 连续失败 N 次后自动熔断, 冷却后自动恢复
    - 健康检查: 定期探测 provider 可用性
    - 降级策略: 主模型不可用时自动切换到备用模型
    - 请求限流: Token Bucket 算法防止 API 超额调用

对标JD: "高可用系统设计" "故障自愈" "容错与降级"
面试亮点: 生产级容错设计的微型实现

设计模式:
    - Circuit Breaker: Closed → Open → Half-Open 三状态
    - Token Bucket: 平滑限流
    - Fallback Chain: 主→备→兜底

使用方式:
    >>> from core.circuit_breaker import CircuitBreaker
    >>> cb = CircuitBreaker(failure_threshold=5, recovery_timeout=60)
    >>> result = cb.call(lambda: some_api_call())
================================================================================
"""

import time
import threading
import logging
from typing import Callable, Optional, Any
from enum import Enum

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# Circuit Breaker (熔断器)
# ═══════════════════════════════════════════════════════════════

class CircuitState(Enum):
    CLOSED = "closed"           # 正常
    OPEN = "open"               # 熔断
    HALF_OPEN = "half_open"     # 半开 (探测)


class CircuitBreaker:
    """
    熔断器 — 防止级联故障。

    三状态转换:
        CLOSED ──(连续失败)──> OPEN ──(冷却超时)──> HALF_OPEN
        HALF_OPEN ──(成功)──> CLOSED
        HALF_OPEN ──(失败)──> OPEN

    使用:
        cb = CircuitBreaker(failure_threshold=5, recovery_timeout=30)
        try:
            result = cb.call(lambda: risky_api_call())
        except CircuitBreakerOpenError:
            # 熔断中，使用降级方案
            result = fallback_value
    """

    def __init__(
        self,
        name: str = "default",
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        half_open_max: int = 2,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max = half_open_max

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._half_open_count = 0
        self._last_failure_time = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def stats(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "last_failure_time": self._last_failure_time,
            }

    def call(self, func: Callable[[], Any], fallback: Any = None) -> Any:
        """
        受熔断器保护地调用函数。

        Args:
            func: 受保护的可调用对象
            fallback: 熔断时的返回值

        Returns:
            函数结果或 fallback 值

        Raises:
            CircuitBreakerOpenError: 熔断中且无 fallback
        """
        with self._lock:
            if self._state == CircuitState.OPEN:
                if time.time() - self._last_failure_time >= self.recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_count = 0
                    logger.info(f"[CB:{self.name}] OPEN → HALF_OPEN (探测)")
                else:
                    if fallback is not None:
                        return fallback
                    raise CircuitBreakerOpenError(
                        f"Circuit '{self.name}' is OPEN. "
                        f"Retry after {self.recovery_timeout - (time.time() - self._last_failure_time):.0f}s"
                    )

        try:
            result = func()
            with self._lock:
                self._on_success()
            return result
        except Exception as e:
            with self._lock:
                self._on_failure()
            if fallback is not None:
                logger.warning(f"[CB:{self.name}] Fallback triggered: {e}")
                return fallback
            raise

    def _on_success(self) -> None:
        if self._state == CircuitState.HALF_OPEN:
            self._half_open_count += 1
            if self._half_open_count >= self.half_open_max:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                logger.info(f"[CB:{self.name}] HALF_OPEN → CLOSED (已恢复)")
        else:
            self._failure_count = 0

    def _on_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.time()

        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            logger.warning(f"[CB:{self.name}] HALF_OPEN → OPEN (探测失败)")
        elif self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN
            logger.warning(
                f"[CB:{self.name}] CLOSED → OPEN "
                f"(连续 {self._failure_count} 次失败)"
            )


class CircuitBreakerOpenError(Exception):
    """熔断器开路异常。"""
    pass


# ═══════════════════════════════════════════════════════════════
# Provider Failover (模型降级)
# ═══════════════════════════════════════════════════════════════

class ProviderFailover:
    """
    Provider 降级链 — 主模型不可用时自动切换到备用。

    用法:
        chain = ProviderFailover(["deepseek", "zhipu", "openai"])
        resp = chain.call(lambda p: factory.invoke(prompt, provider=p))
    """

    def __init__(
        self,
        providers: list[str],
        fallback_value: Any = None,
    ) -> None:
        self.providers = providers
        self.fallback_value = fallback_value
        self._breakers: dict[str, CircuitBreaker] = {
            p: CircuitBreaker(name=p, failure_threshold=3, recovery_timeout=30)
            for p in providers
        }

    def call(
        self,
        func: Callable[[str], Any],
    ) -> tuple[Any, str]:
        """
        按优先级尝试各个 provider，直到成功或全部失败。

        Args:
            func: 接受 provider 字符串并返回结果的函数

        Returns:
            (result, provider_used)

        Raises:
            AllProvidersFailedError: 所有 provider 均失败
        """
        last_error = None
        for provider in self.providers:
            breaker = self._breakers[provider]
            if breaker.state == CircuitState.OPEN:
                logger.debug(f"[Failover] Skip {provider} (熔断中)")
                continue

            try:
                result = breaker.call(lambda: func(provider))
                if result is not None:
                    return result, provider
            except CircuitBreakerOpenError:
                continue
            except Exception as e:
                last_error = e
                logger.warning(f"[Failover] {provider} failed: {e}")
                continue

        if self.fallback_value is not None:
            return self.fallback_value, "fallback"

        raise AllProvidersFailedError(
            f"All providers failed: {self.providers}. "
            f"Last error: {last_error}"
        )

    @property
    def status(self) -> dict:
        return {
            "providers": self.providers,
            "states": {p: self._breakers[p].state.value for p in self.providers},
        }


class AllProvidersFailedError(Exception):
    """所有 Provider 均失败异常。"""
    pass


# ═══════════════════════════════════════════════════════════════
# Token Bucket Rate Limiter (令牌桶限流)
# ═══════════════════════════════════════════════════════════════

class TokenBucket:
    """
    令牌桶限流器。

    原理:
        - 以恒定速率 (rate) 向桶中添加令牌
        - 每次请求需要消耗 1 个令牌
        - 桶满则丢弃多余令牌 (burst 容量)

    用法:
        limiter = TokenBucket(rate=10, burst=20)  # 10 QPS, 最大突发 20
        if limiter.acquire():
            make_api_call()
        else:
            time.sleep(0.1)
    """

    def __init__(self, rate: float = 10.0, burst: int = 20) -> None:
        self.rate = rate          # 每秒补充令牌数
        self.burst = burst        # 桶容量
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
        self._last_refill = now

    def acquire(self, tokens: float = 1.0) -> bool:
        """尝试获取令牌，返回是否成功。"""
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def wait_and_acquire(self, tokens: float = 1.0, timeout: float = 10.0) -> bool:
        """阻塞等待直到获取令牌或超时。"""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.acquire(tokens):
                return True
            time.sleep(1.0 / self.rate)
        return False

    @property
    def available(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens


# ═══════════════════════════════════════════════════════════════
# Health Check (健康检查)
# ═══════════════════════════════════════════════════════════════

class HealthChecker:
    """
    Provider 健康检查器。

    定期探测各 provider 的可用性，更新状态。

    用法:
        checker = HealthChecker()
        status = checker.check_all()
    """

    def __init__(self) -> None:
        self._status: dict[str, dict] = {}

    def check_one(self, provider: str) -> dict:
        """检查单个 provider 的健康状态。"""
        from config.settings import get_settings
        settings = get_settings()

        if not settings.validate_provider(provider):  # type: ignore[arg-type]
            return {
                "provider": provider,
                "healthy": False,
                "reason": "API Key not configured",
                "latency_ms": 0,
            }

        try:
            from core.model_factory import ModelFactory
            factory = ModelFactory()
            t0 = time.perf_counter()
            resp = factory.invoke(
                prompt="ping",
                provider=provider,  # type: ignore[arg-type]
                temperature=0.0,
                max_tokens=5,
            )
            latency = (time.perf_counter() - t0) * 1000

            healthy = resp.success and len(resp.content) > 0
            self._status[provider] = {
                "provider": provider,
                "healthy": healthy,
                "latency_ms": round(latency, 1),
                "reason": "" if healthy else resp.error,
            }
        except Exception as e:
            self._status[provider] = {
                "provider": provider,
                "healthy": False,
                "latency_ms": 0,
                "reason": str(e),
            }

        return self._status[provider]

    def check_all(self) -> list[dict]:
        """检查所有 provider。"""
        from config.settings import get_settings
        settings = get_settings()
        results = []
        for p in settings.all_providers:
            results.append(self.check_one(p))
        return results

    @property
    def healthy_providers(self) -> list[str]:
        """返回所有健康的 provider。"""
        return [p for p, s in self._status.items() if s.get("healthy")]
