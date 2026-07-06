#!/usr/bin/env bash
# ============================================================
# Setup Script / 一键安装脚本 (macOS / Linux)
# Usage: bash scripts/setup.sh
# ============================================================
set -e

echo "=============================================="
echo "  Multi-Model RAG Assistant - Setup"
echo "=============================================="

# Check Python version
echo ""
echo "[1/4] Checking Python..."
python3 --version || { echo "ERROR: Python3 not found"; exit 1; }
PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "  Python $PY_VER detected"

if [ "$(python3 -c "print(int(sys.version_info.minor >= 10))")" != "True" ]; then
    echo "ERROR: Python >= 3.10 required"
    exit 1
fi
echo "  OK"

# Create venv
echo ""
echo "[2/4] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate
echo "  Virtual environment created"

# Install deps
echo ""
echo "[3/4] Installing dependencies..."
pip install -r requirements.txt -q
echo "  Dependencies installed"

# Setup .env
echo ""
echo "[4/4] Setting up configuration..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "  .env created from template - please edit with your API keys"
else
    echo "  .env already exists - skipping"
fi

echo ""
echo "=============================================="
echo "  Setup Complete!"
echo "=============================================="
echo ""
echo "  Next steps:"
echo "  1. Edit .env with your API keys"
echo "  2. Run: source venv/bin/activate"
echo "  3. Test: python tests/test_all.py"
echo "  4. Demo: python scripts/run_demo.py"
echo ""
