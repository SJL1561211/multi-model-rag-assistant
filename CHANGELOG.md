# Changelog

## [2.0.0] - 2024-07

### Added
- **Module 1**: Multi-model unified framework (5 providers: OpenAI/Zhipu/Qwen/DeepSeek/Doubao)
- **Module 2**: Prompt engineering system (scoring, comparison, auto-optimization)
- **Module 3**: RAG knowledge base (FAISS, multi-format loading, anti-hallucination)
- **Module 4**: Business scenarios (document organizing, knowledge QA, content generation)
- Security: API key masking, placeholder detection
- Tests: 6 module tests + 3 scenario comparison tests
- Docs: INSTALL.md, TUTORIAL.md, ARCHITECTURE.md
- CLI: 12 subcommands
- Scripts: setup.sh, run_demo.py

### Changed
- Complete rewrite from v1.0
- Unified response format (UnifiedResponse dataclass)
- Enhanced error handling with tenacity retry

---

## [1.0.0] - 2024-06

### Added
- Basic RAG pipeline with LangChain + FAISS
- Single model call support (OpenAI only)
- Simple CLI with build/ask/chat commands
- Basic .env configuration
