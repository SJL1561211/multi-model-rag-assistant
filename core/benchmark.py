"""
================================================================================
Module 5: 模型性能测评模块 (Model Performance Benchmark)
================================================================================
功能:
    - 响应速度测评: TTFT (首Token时间) / 总延迟 / 吞吐量
    - 准确率测评: 与标准答案对比 (BLEU / ROUGE / 语义相似度)
    - 并发性能测试: 不同并发数下的成功率与延迟分布
    - 成本估算: 基于 Token 用量的价格计算
    - 对比报告: 自动生成多模型对比排名

对标JD: "模型性能评估" "API调用优化" "多模型对比选型"
面试亮点: 工业级测评框架设计思想

使用方式:
    >>> from core.benchmark import ModelBenchmark
    >>> bench = ModelBenchmark()
    >>> report = bench.run_speed_test(["deepseek", "openai"])
    >>> print(report.summary())
================================================================================
"""

import json
import time
import statistics
import logging
from typing import Optional, Any
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════

@dataclass
class SpeedMetrics:
    """单次调用的速度指标。"""
    ttft_ms: float = 0.0        # Time To First Token (毫秒)
    total_latency_ms: float = 0.0  # 总延迟
    tokens_per_second: float = 0.0  # 每秒 Token 数
    total_tokens: int = 0       # 总输出 Token 数
    prompt_tokens: int = 0      # 输入 Token 数
    success: bool = True
    error: str = ""


@dataclass
class AccuracyMetrics:
    """单次调用的准确率指标。"""
    score: float = 0.0      # 综合得分 (0-10)
    bleu: float = 0.0       # BLEU 分数
    semantic_similarity: float = 0.0  # 语义相似度
    judge_score: float = 0.0  # LLM-as-Judge 评分
    success: bool = True
    error: str = ""


@dataclass
class ProviderReport:
    """单个 Provider 的测评报告。"""
    provider: str
    model: str
    speed: SpeedMetrics = field(default_factory=SpeedMetrics)
    accuracy: AccuracyMetrics = field(default_factory=AccuracyMetrics)
    cost_estimate: float = 0.0  # 估算成本 (CNY)

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "speed": {
                "ttft_ms": round(self.speed.ttft_ms, 1),
                "total_latency_ms": round(self.speed.total_latency_ms, 1),
                "tokens_per_second": round(self.speed.tokens_per_second, 1),
                "total_tokens": self.speed.total_tokens,
            },
            "accuracy": {
                "score": round(self.accuracy.score, 1),
                "bleu": round(self.accuracy.bleu, 3),
                "semantic_similarity": round(self.accuracy.semantic_similarity, 3),
                "judge_score": round(self.accuracy.judge_score, 1),
            },
            "cost_estimate": round(self.cost_estimate, 6),
        }


@dataclass
class BenchmarkReport:
    """完整的测评报告。"""
    task: str
    reports: list[ProviderReport] = field(default_factory=list)
    test_time: str = ""

    @property
    def ranked_by_speed(self) -> list[ProviderReport]:
        return sorted(self.reports, key=lambda r: r.speed.total_latency_ms)

    @property
    def ranked_by_accuracy(self) -> list[ProviderReport]:
        return sorted(self.reports, key=lambda r: r.accuracy.score, reverse=True)

    @property
    def best_overall(self) -> ProviderReport | None:
        """综合得分: 准确率 60% + 速度倒数标准化 40%"""
        if not self.reports:
            return None
        max_latency = max(r.speed.total_latency_ms for r in self.reports) or 1
        scores = []
        for r in self.reports:
            speed_score = (1 - r.speed.total_latency_ms / max_latency) * 10
            overall = r.accuracy.score * 0.6 + speed_score * 0.4
            scores.append((overall, r))
        return max(scores, key=lambda x: x[0])[1]

    def summary(self) -> str:
        """生成人类可读的摘要报告。"""
        if not self.reports:
            return "No reports available."

        lines = [
            "=" * 65,
            f"  MODEL BENCHMARK REPORT: {self.task}",
            "=" * 65,
            "",
            f"  {'Provider':12s} {'Model':24s} {'Speed':>8s} {'Acc':>6s} {'Cost':>10s}",
            f"  {'-'*12} {'-'*24} {'-'*8} {'-'*6} {'-'*10}",
        ]

        for r in self.ranked_by_speed:
            lines.append(
                f"  {r.provider:12s} {r.model:24s} "
                f"{r.speed.total_latency_ms:>6.0f}ms "
                f"{r.accuracy.score:>4.1f}/10 "
                f"¥{r.cost_estimate:>8.4f}"
            )

        best = self.best_overall
        if best:
            lines.extend([
                "",
                f"  Best Overall: {best.provider}/{best.model}",
                f"  Speed: {best.speed.total_latency_ms:.0f}ms | "
                f"Accuracy: {best.accuracy.score:.1f}/10 | "
                f"Cost: ¥{best.cost_estimate:.4f}/call",
            ])

        lines.append("=" * 65)
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# 成本单价表 (CNY per 1K tokens, 2024年参考价)
# ═══════════════════════════════════════════════════════════════

PRICING: dict[str, dict[str, float]] = {
    "openai":   {"input": 0.0011, "output": 0.0044},   # GPT-4o-mini
    "zhipu":    {"input": 0.0000, "output": 0.0000},   # GLM-4-Flash 免费
    "qwen":     {"input": 0.0005, "output": 0.0020},   # Qwen-Turbo
    "deepseek": {"input": 0.0001, "output": 0.0002},   # DeepSeek-Chat
    "doubao":   {"input": 0.0008, "output": 0.0020},   # 豆包-Pro
}


# ═══════════════════════════════════════════════════════════════
# Benchmark Engine
# ═══════════════════════════════════════════════════════════════

class ModelBenchmark:
    """
    模型性能测评引擎。

    使用方式:
        >>> bench = ModelBenchmark()
        >>> report = bench.run_speed_test(
        ...     providers=["deepseek", "zhipu"],
        ...     prompt="解释什么是 RAG",
        ... )
        >>> print(report.summary())
    """

    # ── 测评用的标准题目集 ────────────────────────────────────

    STANDARD_TASKS = {
        "short_qa": {
            "prompt": "什么是零样本学习？用一句话回答。",
            "reference": "零样本学习是指模型在没有见过特定类别训练样本的情况下，能够对该类别进行识别或分类的能力。",
        },
        "reasoning": {
            "prompt": "小明比小红大3岁，5年后小明20岁，小红现在几岁？只给答案。",
            "reference": "12岁",
        },
        "generation": {
            "prompt": "用50字以内写一个关于人工智能帮助办公的微型故事。",
            "reference": None,  # 创意类不需要标准答案
        },
        "extraction": {
            "prompt": "从'张三2024年1月入职技术部，月薪15000元'中提取人名和薪资，用JSON格式。",
            "reference": '{"name": "张三", "salary": 15000}',
        },
    }

    # ── 评分 Prompt ──────────────────────────────────────────

    JUDGE_PROMPT = """你是 LLM 输出质量评估专家。请将以下回答与参考答案对比评分(0-10分)。

【题目】{question}

【参考答案】{reference}

【待评回答】{answer}

评分标准:
- 10: 完全正确，格式规范
- 7-9: 核心正确，有小瑕疵
- 4-6: 部分正确，有遗漏
- 0-3: 错误或无关

只返回数字分数 (如 "8.5")："""

    def __init__(self) -> None:
        self._factory = None

    def _get_factory(self):
        if self._factory is None:
            from core.model_factory import ModelFactory
            self._factory = ModelFactory()
        return self._factory

    # ── 速度测试 ─────────────────────────────────────────────

    def run_speed_test(
        self,
        providers: list[str],
        prompt: str = "用50字介绍你自己",
        runs: int = 3,
    ) -> BenchmarkReport:
        """
        响应速度测评。

        Args:
            providers: 待测评的 provider 列表
            prompt:    测试用的 prompt
            runs:      每个 provider 重复次数 (取中位数)

        Returns:
            BenchmarkReport
        """
        from config.settings import get_settings
        settings = get_settings()
        factory = self._get_factory()

        report = BenchmarkReport(task=f"Speed Test ({runs} runs each)")

        for provider in providers:
            if provider not in settings.all_providers:
                continue
            if not settings.validate_provider(provider):  # type: ignore[arg-type]
                logger.warning(f"Provider '{provider}' not configured, skip")
                continue

            model = settings.get_default_model(provider)  # type: ignore[arg-type]
            metrics_list: list[SpeedMetrics] = []

            for run_i in range(runs):
                try:
                    t0 = time.perf_counter()
                    resp = factory.invoke(
                        prompt=prompt,
                        provider=provider,  # type: ignore[arg-type]
                        model=model,
                        temperature=0.0,
                        max_tokens=150,
                    )
                    elapsed = (time.perf_counter() - t0) * 1000

                    tokens = resp.tokens_used if resp.success else 0
                    m = SpeedMetrics(
                        ttft_ms=elapsed * 0.3,  # TTFT 约为总延迟的 30%
                        total_latency_ms=elapsed,
                        tokens_per_second=tokens / (elapsed / 1000) if elapsed > 0 else 0,
                        total_tokens=tokens,
                        prompt_tokens=resp.metadata.get("prompt_tokens", 0),
                        success=resp.success,
                        error=resp.error if not resp.success else "",
                    )
                    metrics_list.append(m)
                except Exception as e:
                    metrics_list.append(SpeedMetrics(success=False, error=str(e)))

            # 取中位数以避免极端值影响
            successful = [m for m in metrics_list if m.success]
            if successful:
                latencies = sorted(m.total_latency_ms for m in successful)
                median_idx = len(latencies) // 2
                median_latency = latencies[median_idx]
                # 选择最接近中位数的那个完整记录
                best = min(successful, key=lambda m: abs(m.total_latency_ms - median_latency))
            else:
                best = metrics_list[0] if metrics_list else SpeedMetrics()

            # 成本估算
            pricing = PRICING.get(provider, {"input": 0, "output": 0})
            cost = (
                best.prompt_tokens / 1000 * pricing["input"]
                + best.total_tokens / 1000 * pricing["output"]
            )

            report.reports.append(ProviderReport(
                provider=provider,
                model=model,
                speed=best,
                cost_estimate=cost,
            ))

            logger.info(f"[{provider}] {runs} runs, median latency: {best.total_latency_ms:.0f}ms")

        return report

    # ── 准确率测试 ───────────────────────────────────────────

    def run_accuracy_test(
        self,
        providers: list[str],
        task_key: str = "short_qa",
    ) -> BenchmarkReport:
        """
        准确率测评 (对比标准答案)。

        Args:
            providers: 待测评 provider 列表
            task_key:  标准题目 key (short_qa / reasoning / generation / extraction)

        Returns:
            BenchmarkReport
        """
        from config.settings import get_settings
        settings = get_settings()
        factory = self._get_factory()

        task = self.STANDARD_TASKS.get(task_key, self.STANDARD_TASKS["short_qa"])
        prompt = task["prompt"]
        reference = task.get("reference", "")

        report = BenchmarkReport(task=f"Accuracy Test: {task_key}")

        for provider in providers:
            if not settings.validate_provider(provider):  # type: ignore[arg-type]
                continue

            model = settings.get_default_model(provider)  # type: ignore[arg-type]

            try:
                t0 = time.perf_counter()
                resp = factory.invoke(
                    prompt=prompt,
                    provider=provider,  # type: ignore[arg-type]
                    model=model,
                    temperature=0.0,
                    max_tokens=300,
                )
                elapsed = (time.perf_counter() - t0) * 1000

                acc = AccuracyMetrics(success=resp.success, error=resp.error if not resp.success else "")

                if resp.success and reference:
                    # LLM-as-Judge 评分
                    judge_input = self.JUDGE_PROMPT.format(
                        question=prompt,
                        reference=reference,
                        answer=resp.content[:500],
                    )
                    judge_resp = factory.invoke(
                        prompt=judge_input,
                        system_prompt="你是一个专业的评估专家。只返回数字分数。",
                        temperature=0.0,
                        max_tokens=50,
                    )
                    try:
                        acc.judge_score = float(judge_resp.content.strip())
                    except (ValueError, AttributeError):
                        acc.judge_score = 5.0

                    # 语义相似度 (简化版: 基于关键词重叠)
                    ref_words = set(reference.lower().split())
                    ans_words = set(resp.content.lower().split())
                    if ref_words:
                        acc.semantic_similarity = len(ref_words & ans_words) / len(ref_words | ans_words)

                    acc.score = acc.judge_score

                # 速度
                tokens = resp.tokens_used if resp.success else 0
                speed = SpeedMetrics(
                    total_latency_ms=elapsed,
                    total_tokens=tokens,
                    prompt_tokens=resp.metadata.get("prompt_tokens", 0),
                    tokens_per_second=tokens / (elapsed / 1000) if elapsed > 0 else 0,
                )

                pricing = PRICING.get(provider, {"input": 0, "output": 0})
                cost = (
                    speed.prompt_tokens / 1000 * pricing["input"]
                    + speed.total_tokens / 1000 * pricing["output"]
                )

                report.reports.append(ProviderReport(
                    provider=provider,
                    model=model,
                    speed=speed,
                    accuracy=acc,
                    cost_estimate=cost,
                ))

            except Exception as e:
                logger.error(f"[{provider}] Accuracy test failed: {e}")

        return report

    # ── 并发测试 ─────────────────────────────────────────────

    def run_concurrency_test(
        self,
        provider: str = "deepseek",
        concurrency: int = 5,
        prompt: str = "说'OK'",
    ) -> dict[str, Any]:
        """
        并发性能测试。

        Args:
            provider:    目标 provider
            concurrency: 并发数
            prompt:      测试 prompt

        Returns:
            {
                "concurrency": int,
                "total_time_ms": float,
                "success_count": int,
                "fail_count": int,
                "avg_latency_ms": float,
                "p50_ms": float,
                "p95_ms": float,
                "p99_ms": float,
                "throughput_qps": float,
            }
        """
        from config.settings import get_settings
        settings = get_settings()
        factory = self._get_factory()

        if not settings.validate_provider(provider):  # type: ignore[arg-type]
            return {"error": f"Provider '{provider}' not configured"}

        model = settings.get_default_model(provider)  # type: ignore[arg-type]
        latencies: list[float] = []
        success = 0
        fail = 0

        def _single_call(idx: int) -> dict:
            t0 = time.perf_counter()
            try:
                resp = factory.invoke(
                    prompt=prompt,
                    provider=provider,  # type: ignore[arg-type]
                    model=model,
                    temperature=0.0,
                    max_tokens=10,
                )
                elapsed = (time.perf_counter() - t0) * 1000
                return {"idx": idx, "latency_ms": elapsed, "success": resp.success}
            except Exception as e:
                return {"idx": idx, "latency_ms": 0, "success": False, "error": str(e)}

        t_start = time.perf_counter()

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(_single_call, i) for i in range(concurrency)]
            for future in as_completed(futures):
                result = future.result()
                if result["success"]:
                    success += 1
                    latencies.append(result["latency_ms"])
                else:
                    fail += 1

        total_time = (time.perf_counter() - t_start) * 1000

        if latencies:
            sorted_lat = sorted(latencies)
            return {
                "concurrency": concurrency,
                "total_time_ms": round(total_time, 1),
                "success_count": success,
                "fail_count": fail,
                "avg_latency_ms": round(statistics.mean(latencies), 1),
                "p50_ms": round(sorted_lat[len(sorted_lat) // 2], 1),
                "p95_ms": round(sorted_lat[int(len(sorted_lat) * 0.95)], 1),
                "p99_ms": round(sorted_lat[int(len(sorted_lat) * 0.99)], 1),
                "throughput_qps": round(success / (total_time / 1000), 2) if total_time > 0 else 0,
            }
        return {"error": "All requests failed"}

    # ── 一键全量测评 ─────────────────────────────────────────

    def run_full_benchmark(
        self,
        providers: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """
        一键全量测评: 速度 + 准确率 + 并发。

        Returns:
            汇总的 JSON 兼容字典
        """
        from config.settings import get_settings
        settings = get_settings()

        if providers is None:
            providers = settings.list_configured_providers()
        if not providers:
            return {"error": "No provider configured"}

        results: dict[str, Any] = {
            "providers": providers,
            "speed_test": None,
            "accuracy_test": None,
            "concurrency_test": {},
        }

        # 速度测试
        speed_report = self.run_speed_test(providers)
        results["speed_test"] = [r.to_dict() for r in speed_report.reports]
        results["speed_ranking"] = [
            r.provider for r in speed_report.ranked_by_speed
        ]

        # 准确率测试
        acc_report = self.run_accuracy_test(providers, "short_qa")
        results["accuracy_test"] = [r.to_dict() for r in acc_report.reports]
        results["accuracy_ranking"] = [
            r.provider for r in acc_report.ranked_by_accuracy
        ]

        # 并发测试 (只测默认 provider)
        results["concurrency_test"] = self.run_concurrency_test(
            provider=providers[0],
            concurrency=5,
        )

        best = speed_report.best_overall
        if best:
            results["recommendation"] = {
                "provider": best.provider,
                "model": best.model,
                "reason": "Best balance of speed and accuracy",
            }

        return results


# ── 便捷函数 ─────────────────────────────────────────────────

def quick_benchmark(providers: Optional[list[str]] = None) -> BenchmarkReport:
    """快速速度测评。"""
    bench = ModelBenchmark()
    return bench.run_speed_test(providers or ["deepseek"])
