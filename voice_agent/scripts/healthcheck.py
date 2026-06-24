#!/usr/bin/env python3
"""
scripts/healthcheck.py
Verifies every component of the voice agent pipeline.
Run from the voice_agent/ directory:
    python scripts/healthcheck.py
"""

import os
import sys
import traceback
from pathlib import Path

# ── Project root on sys.path ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # …/voice_agent/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Parse .env without any project imports ────────────────────────────────────
_env: dict[str, str] = {}
for candidate in (PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.example"):
    if candidate.exists():
        for line in candidate.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                _env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        break

def _cfg(key: str, default: str) -> str:
    return _env.get(key, os.environ.get(key, default))

STT_MODEL   = _cfg("STT_MODEL",   "base")
STT_DEVICE  = _cfg("STT_DEVICE",  "auto")
STT_COMPUTE = _cfg("STT_COMPUTE_TYPE", "int8")
LLM_MODEL   = _cfg("LLM_MODEL",   "qwen3:8b")
OLLAMA_HOST = _cfg("OLLAMA_HOST",  "http://localhost:11434")
TTS_VOICE   = _cfg("TTS_VOICE",   "af_sky")

# ── Helpers ───────────────────────────────────────────────────────────────────
PASS = "  \u2714"
FAIL = "  \u2718"
all_ok = True


def check(label: str, fn):
    global all_ok
    try:
        fn()
        print(f"{PASS}  {label}")
        return True
    except Exception as exc:
        print(f"{FAIL}  {label}")
        print(f"      {exc}")
        all_ok = False
        return False


# ── 1. Audio ──────────────────────────────────────────────────────────────────
def _check_audio():
    import sounddevice as sd
    devs = sd.query_devices()
    inputs = [d for d in devs if d["max_input_channels"] > 0]
    assert inputs, "No microphone / input device found"

check("Audio device (sounddevice)", _check_audio)

# ── 2. VAD ────────────────────────────────────────────────────────────────────
def _check_vad():
    import webrtcvad
    webrtcvad.Vad(2)

check("VAD (webrtcvad-wheels)", _check_vad)

# ── 3. STT ────────────────────────────────────────────────────────────────────
def _check_whisper():
    from faster_whisper import WhisperModel
    print(f"\n      Loading Whisper '{STT_MODEL}' …", end="", flush=True)
    WhisperModel(STT_MODEL, device=STT_DEVICE, compute_type=STT_COMPUTE)
    print(" ok")

check("STT – faster-whisper", _check_whisper)

# ── 4. LLM ────────────────────────────────────────────────────────────────────
def _check_ollama():
    import ollama
    client = ollama.Client(host=OLLAMA_HOST)
    try:
        resp = client.list()
    except Exception as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_HOST}. "
            "Make sure 'ollama serve' is running."
        ) from exc
    names = [m.get("model", m.get("name", "")) for m in resp.get("models", [])]
    found = any(LLM_MODEL in n for n in names)
    assert found, (
        f"Model '{LLM_MODEL}' not pulled yet.\n"
        f"      Run: ollama pull {LLM_MODEL}\n"
        f"      Available: {names or '(none)'}"
    )

check("LLM – Ollama", _check_ollama)

# ── 5. TTS (Kokoro-ONNX) ──────────────────────────────────────────────────────
def _check_tts():
    import urllib.request
    from kokoro_onnx import Kokoro

    _BASE_URL  = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
    _CACHE_DIR = Path.home() / ".cache" / "kokoro"
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _ensure(filename: str) -> str:
        dest = _CACHE_DIR / filename
        if not dest.exists():
            print(f"\n      Downloading {filename} …", end="", flush=True)
            urllib.request.urlretrieve(f"{_BASE_URL}/{filename}", dest)
        return str(dest)

    print(f"\n      Downloading Kokoro model files (first run only) …", end="", flush=True)
    model_path  = _ensure("kokoro-v1.0.onnx")
    voices_path = _ensure("voices-v1.0.bin")
    kokoro = Kokoro(model_path, voices_path)

    # Quick smoke-test synthesis
    print(" synthesising …", end="", flush=True)
    samples, sr = kokoro.create("test", voice=TTS_VOICE, speed=1.0, lang="en-us")
    assert len(samples) > 0, "TTS returned empty audio"
    print(" ok")

check("TTS – Kokoro-ONNX", _check_tts)

# ── Result ────────────────────────────────────────────────────────────────────
print()
if all_ok:
    print("All checks passed \u2714")
    print("Run:  python voice_agent.py")
else:
    print("Some checks failed. Fix the errors above, then re-run.")
    sys.exit(1)