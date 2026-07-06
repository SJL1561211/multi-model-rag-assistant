# -*- coding: utf-8 -*-
"""
================================================================================
Functional Test Suite — covers all 4 core modules + utils
Run: python tests/test_all.py  or  python -m pytest tests/ -v
================================================================================
"""

import sys
import io
import os
from pathlib import Path

# Fix Windows GBK encoding for emoji
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CHECK = "[PASS]"
WARN = "[WARN]"
FAIL = "[FAIL]"


def test_config() -> None:
    """Test config module."""
    print("\n=== 1. Config Module ===")

    from config.settings import get_settings
    settings = get_settings()

    assert settings.PROJECT_ROOT.exists(), "Project root does not exist"
    assert settings.DEFAULT_PROVIDER in settings.all_providers, "Invalid default provider"
    assert len(settings.all_providers) == 6, f"Expected 6 providers, got {len(settings.all_providers)}"

    print(f"  {CHECK} Project root: {settings.PROJECT_ROOT}")
    print(f"  {CHECK} Default Provider: {settings.DEFAULT_PROVIDER}")
    print(f"  {CHECK} Default Model: {settings.DEFAULT_MODEL}")
    print(f"  {CHECK} All Providers: {settings.all_providers}")
    print(f"  {CHECK} Chunk Size: {settings.CHUNK_SIZE}")


def test_model_factory() -> None:
    """Test Module 1: Model Factory (structure only, no API call)."""
    print("\n=== 2. Model Factory ===")

    from core.model_factory import ModelFactory

    factory = ModelFactory()
    models = factory.list_models()

    assert len(models) >= 5, f"Expected at least 5 chat providers, got {len(models)}"
    assert "deepseek" in models
    assert "openai" in models
    assert "zhipu" in models
    assert "qwen" in models
    assert "doubao" in models

    print(f"  {CHECK} Model list: {len(models)} providers")

    from config.settings import get_settings
    settings = get_settings()
    if settings.validate():
        try:
            llm = factory.get_langchain_model()
            print(f"  {CHECK} LangChain model: {llm.model_name}")
        except Exception as e:
            print(f"  {WARN} LangChain model creation failed: {e}")
    else:
        print(f"  {WARN} Skipped LangChain test (API Key not configured)")


def test_prompt_engine() -> None:
    """Test Module 2: Prompt Engineering System."""
    print("\n=== 3. Prompt Engineering ===")

    from core.prompt_engine import (
        PromptLibrary, PromptTemplate, Scenario, PromptScore
    )

    # Template library
    lib = PromptLibrary()
    assert len(lib) >= 5, f"Expected >=5 templates, got {len(lib)}"

    print(f"  {CHECK} Builtin templates: {len(lib)}")
    for name in lib.list_all():
        tmpl = lib.get(name)
        print(f"     [{tmpl.scenario.value}] {name} v{tmpl.version}")

    # Template formatting
    tmpl = lib.get("office_doc_organizer")
    system, user = tmpl.format(input="test text")
    assert "test text" in user
    assert len(system) > 50
    print(f"  {CHECK} Format: system={len(system)}chars, user={len(user)}chars")

    # Scoring
    score = PromptScore(template_name="test", clarity=8.5, completeness=7.0, usability=9.0)
    assert score.total > 0
    assert score.grade
    print(f"  {CHECK} Score: {score.total:.1f}/10 [{score.grade}]")


def test_rag_engine() -> None:
    """Test Module 3: RAG Engine."""
    print("\n=== 4. RAG Engine ===")

    from core.rag_engine import (
        DocumentLoader, TextChunker, VectorStoreManager
    )
    from langchain_core.documents import Document

    # Document loader
    assert len(DocumentLoader.SUPPORTED_FORMATS) == 4
    print(f"  {CHECK} Supported formats: {DocumentLoader.SUPPORTED_FORMATS}")

    # Chunker
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)
    assert chunker.chunk_size == 500
    assert chunker.chunk_overlap == 50

    docs = [
        Document(
            page_content="This is a test document. " * 100,
            metadata={"source": "test.txt"},
        )
    ]
    chunks = chunker.split(docs)
    assert len(chunks) > 1, f"Expected multiple chunks, got {len(chunks)}"
    print(f"  {CHECK} Chunking: {len(docs)} doc -> {len(chunks)} chunks")

    # VectorStoreManager
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = VectorStoreManager(store_path=tmpdir)
        assert not mgr._index_exists()
        print(f"  {CHECK} VectorStoreManager: path={tmpdir}")


def test_business_service() -> None:
    """Test Module 4: Business Services."""
    print("\n=== 5. Business Services ===")

    from core.business_service import DocumentOrganizer, KnowledgeQA, ContentGenerator

    # DocumentOrganizer
    org = DocumentOrganizer()
    assert org.PROMPT_CLEANUP
    assert org.PROMPT_STRUCTURE
    assert org.PROMPT_EMAIL
    print(f"  {CHECK} DocumentOrganizer: 4 prompts defined")

    # KnowledgeQA
    qa = KnowledgeQA()
    assert qa.QA_PROMPT
    print(f"  {CHECK} KnowledgeQA: ready={qa.is_ready}")

    # ContentGenerator
    gen = ContentGenerator()
    assert gen.PROMPT_OPERATION
    assert gen.PROMPT_RECRUITMENT
    assert gen.PROMPT_EMAIL_GEN
    print(f"  {CHECK} ContentGenerator: 3 prompts defined")


def test_utils() -> None:
    """Test utility modules."""
    print("\n=== 6. Utility Modules ===")

    from utils.validators import validate_text_input, validate_model_params
    from utils.formatters import UnifiedResponse, format_document_context
    from langchain_core.documents import Document

    # Text validation
    ok, err = validate_text_input("")
    assert not ok, "Empty text should fail"
    ok, err = validate_text_input("hello world")
    assert ok, f"Normal text should pass: {err}"
    print(f"  {CHECK} validate_text_input: empty='{err[:30]}' normal=OK")

    # Model params
    ok, err = validate_model_params(temperature=0.5)
    assert ok, f"Valid params failed: {err}"
    ok, err = validate_model_params(temperature=3.0)
    assert not ok, "Out-of-range temperature should fail"
    print(f"  {CHECK} validate_model_params: temp=0.5 OK, temp=3.0 rejected")

    # UnifiedResponse
    resp = UnifiedResponse(
        success=True,
        content="test content",
        model="test-model",
        provider="test-provider",
        tokens_used=100,
        latency_ms=150.5,
    )
    d = resp.to_dict()
    assert d["success"] is True
    json_str = resp.to_json()
    assert "test content" in json_str
    print(f"  {CHECK} UnifiedResponse: dict_keys={list(d.keys())}, json_len={len(json_str)}")

    # format_document_context
    docs = [
        Document(page_content="Doc 1 content", metadata={"source": "test1.txt", "score": 0.95}),
        Document(page_content="Doc 2 content", metadata={"source": "test2.txt", "score": 0.80}),
    ]
    ctx = format_document_context(docs, show_scores=True)
    assert "test1" in ctx and "test2" in ctx
    print(f"  {CHECK} format_document_context: {len(ctx)} chars")


def run_all() -> None:
    """Run all tests."""
    print("=" * 60)
    print("  Multi-Model RAG Assistant - Functional Tests")
    print("=" * 60)

    tests = [
        test_config,
        test_model_factory,
        test_prompt_engine,
        test_rag_engine,
        test_business_service,
        test_utils,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"\n  {FAIL} {test_fn.__name__}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'=' * 60}")
    print(f"  Results: {passed} passed / {failed} failed / {len(tests)} total")
    print(f"{'=' * 60}")

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_all()
