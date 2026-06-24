#!/usr/bin/env python3
"""
scripts/setup_ollama.py
Pulls the configured LLM model from Ollama.
Run once after installing Ollama:
    python scripts/setup_ollama.py          # from inside voice_agent/
    python3 scripts/setup_ollama.py         # same
"""

import os
import subprocess
import sys
from pathlib import Path

# ── Locate project root and load .env ─────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent          # …/voice_agent/scripts
PROJECT_ROOT = SCRIPT_DIR.parent                      # …/voice_agent

env_file = PROJECT_ROOT / ".env"
if not env_file.exists():
    env_file = PROJECT_ROOT / ".env.example"

# Parse .env manually so we don't need any imports yet
_env: dict[str, str] = {}
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            _env[k.strip()] = v.strip().strip('"').strip("'")

OLLAMA_HOST = _env.get("OLLAMA_HOST", os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
LLM_MODEL   = _env.get("LLM_MODEL",   os.environ.get("LLM_MODEL",   "qwen3:8b"))

# ── Pull the model ─────────────────────────────────────────────────────────────
print(f"Host  : {OLLAMA_HOST}")
print(f"Model : {LLM_MODEL}")
print()

result = subprocess.run(["ollama", "pull", LLM_MODEL], check=False)
if result.returncode != 0:
    print("\n[ERROR] 'ollama pull' failed.")
    print("  • Is Ollama installed?  https://ollama.com/download")
    print("  • Is the server running?  Run: ollama serve")
    sys.exit(1)

print(f"\n✔  Model '{LLM_MODEL}' is ready.")
print("Run the health check:  python scripts/healthcheck.py")
print("Start the agent:       python voice_agent.py")