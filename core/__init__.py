"""
================================================================================
核心引擎模块 — 全部子系统统一导出 (M1-M7)
================================================================================
"""

# M1: 多模型统一调用框架
from .model_factory import (
    ModelFactory,
    quick_invoke,
)

# M2: 精细化 Prompt 工程系统
from .prompt_engine import (
    Scenario,
    PromptTemplate,
    PromptLibrary,
    PromptScorer,
    PromptScore,
    PromptComparator,
    CompareResult,
    PromptOptimizer,
)

# M3: 轻量化 RAG 知识库 (增强版)
from .rag_engine import (
    DocumentLoader,
    TextChunker,
    EmbeddingManager,
    VectorStoreManager,
    RAGPipeline,
)

# M4: 业务场景落地
from .business_service import (
    DocumentOrganizer,
    KnowledgeQA,
    ContentGenerator,
    RecruitmentPipeline,
    demo_recruitment,
    demo_email_expense,
)

# M5: 模型性能测评
from .benchmark import (
    ModelBenchmark,
    BenchmarkReport,
    ProviderReport,
    SpeedMetrics,
    AccuracyMetrics,
    quick_benchmark,
)

# M6: Prompt 迭代日志
from .prompt_logger import (
    PromptLogger,
    PromptVersion,
    log_prompt,
)

# M7: 容错与熔断
from .circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    ProviderFailover,
    AllProvidersFailedError,
    TokenBucket,
    HealthChecker,
)

__all__ = [
    # M1 - Model Factory
    "ModelFactory",
    "quick_invoke",
    # M2 - Prompt Engine
    "Scenario",
    "PromptTemplate",
    "PromptLibrary",
    "PromptScorer",
    "PromptScore",
    "PromptComparator",
    "CompareResult",
    "PromptOptimizer",
    # M3 - RAG Engine
    "DocumentLoader",
    "TextChunker",
    "EmbeddingManager",
    "VectorStoreManager",
    "RAGPipeline",
    # M4 - Business Service
    "DocumentOrganizer",
    "KnowledgeQA",
    "ContentGenerator",
    # M5 - Benchmark
    "ModelBenchmark",
    "BenchmarkReport",
    "ProviderReport",
    "SpeedMetrics",
    "AccuracyMetrics",
    "quick_benchmark",
    # M6 - Prompt Logger
    "PromptLogger",
    "PromptVersion",
    "log_prompt",
    # M7 - Circuit Breaker
    "CircuitBreaker",
    "CircuitBreakerOpenError",
    "ProviderFailover",
    "AllProvidersFailedError",
    "TokenBucket",
    "HealthChecker",
]
