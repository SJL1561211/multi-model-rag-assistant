# Contributing Guide

Thanks for your interest in contributing!

## How to Contribute

### Report Bugs
Open an issue with:
- Python version
- OS
- Error message + stack trace
- Steps to reproduce

### Propose Features
Open an issue describing:
- What problem it solves
- Suggested implementation approach

### Pull Requests
1. Fork the repo
2. Create a feature branch
3. Write tests for new functionality
4. Ensure `python tests/test_all.py` passes
5. Submit PR with clear description

## Code Style
- Type hints on all public functions
- Docstrings (Google style) for public APIs
- Chinese comments allowed, English preferred for code identifiers
- Keep modules focused (single responsibility)

## Development Setup
```bash
pip install -r requirements.txt
pip install pytest pytest-asyncio  # for testing
```
