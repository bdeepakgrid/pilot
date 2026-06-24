# PILOT – Phase-1 Voice Agent

A fully **local**, multilingual voice AI assistant. No cloud APIs, no usage limits.

**Pipeline:** Microphone → VAD → Whisper STT → Ollama LLM → TTS → Speaker

---

## Features

- **Local-first** — STT, LLM, and optional TTS all run on-device via Ollama and faster-whisper
- **Multilingual** — auto-detects spoken language; responds and speaks back in the same language (40+ via Edge-TTS)
- **Speaker verification** — enroll voice profiles so only authorised speakers get a response
- **VAD** — WebRTC Voice Activity Detection stops recording automatically on silence
- **Offline fallback** — Kokoro-ONNX TTS kicks in if Edge-TTS is unavailable
- **Conversation memory** — maintains rolling multi-turn history per session

---

## Project Structure

```
├── voice_agent.py        # Main entry point (interactive / once / text modes)
├── enroll_server.py      # Flask server for browser-based speaker enrollment
├── enrollment.html       # Enrollment UI (open in browser after starting enroll_server.py)
├── .env                  # Your local config (copy from .env.example)
├── .env.example          # All available settings with defaults and comments
├── requirements.txt      # Python dependencies
├── config/
│   ├── __init__.py
│   └── settings.py       # Pydantic-settings config (reads from .env)
└── core/
    ├── __init__.py
    ├── recorder.py        # Microphone capture with WebRTC VAD
    ├── stt.py             # faster-whisper speech-to-text
    ├── llm.py             # Ollama LLM client with conversation memory
    ├── tts.py             # Edge-TTS (multilingual) + Kokoro (offline fallback)
    └── speaker.py         # Speaker verification with SQLite backing
```

---

## Prerequisites

| Dependency | Purpose | Install |
|---|---|---|
| Python 3.10+ | Runtime | [python.org](https://python.org) |
| [Ollama](https://ollama.com/download) | Local LLM server | `ollama serve` |
| ffmpeg | Audio decoding for TTS and enrollment | `brew install ffmpeg` / `apt install ffmpeg` |

Pull at least one LLM model before starting:

```bash
ollama pull qwen3:8b        # recommended (~4.9 GB)
# or: ollama pull llama3 | phi3 | gemma:7b
```

---

## Setup

```bash
# 1. Clone and enter the repo
git clone <your-repo-url> && cd pilot

# 2. Create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and configure your .env
cp .env.example .env
# Edit .env – at minimum set SPEAKER_HF_TOKEN (see Speaker Verification below)
```

---

## Running the Agent

```bash
# Interactive mode (default) — mic in, voice out, loops until you say "exit"
python voice_agent.py

# Single turn then exit
python voice_agent.py --once

# Text input mode — type instead of speaking, TTS still plays
python voice_agent.py --text

# Skip speaker verification (useful during development / before enrollment)
python voice_agent.py --no-verify
```

### Wake / exit commands

| Say | Effect |
|---|---|
| `"exit"` / `"quit"` / `"goodbye"` | End the session |
| `"clear history"` / `"reset"` | Wipe conversation memory |

---

## Speaker Verification

PILOT uses [WeSpeaker ResNet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) (via pyannote.audio) to verify that the speaker is an enrolled user. Voice embeddings are stored locally in `~/.pilot/pilot.db`.

If **no profiles are enrolled**, access is open to everyone. Once at least one profile is enrolled, unrecognised voices are rejected.

### Enrolling a voice profile

1. Set your HuggingFace token in `.env` (one-time, for model download):
   ```
   SPEAKER_HF_TOKEN=hf_...
   ```
   Accept the model license at [huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) first.

2. Start the enrollment server:
   ```bash
   python enroll_server.py
   ```

3. Open `http://localhost:5050` in your browser, enter a name, record 3 voice samples, and click **Enroll**.

The model is cached locally after the first download and works fully offline from then on.

---

## Configuration Reference

All settings live in `.env`. Key options:

### STT (faster-whisper)

| Variable | Default | Options |
|---|---|---|
| `STT_MODEL` | `base` | `tiny`, `base`, `small`, `medium`, `large-v3` |
| `STT_DEVICE` | `auto` | `cpu`, `cuda`, `auto` |
| `STT_COMPUTE_TYPE` | `int8` | `int8`, `float16`, `float32` |
| `STT_LANGUAGE` | `auto` | BCP-47 code or `auto` |

### LLM (Ollama)

| Variable | Default | Notes |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Change if Ollama runs on another host |
| `LLM_MODEL` | `qwen3:8b` | Must be pulled first with `ollama pull` |
| `LLM_MAX_TOKENS` | `300` | Max tokens per response |
| `LLM_SYSTEM_PROMPT` | *(see .env)* | Override the agent's persona |

### TTS

| Variable | Default | Notes |
|---|---|---|
| `TTS_ENGINE` | `edge` | `edge` (multilingual, needs internet) or `kokoro` (English-only, offline) |
| `TTS_SPEED` | `1.0` | Speech speed multiplier |
| `TTS_KOKORO_VOICE` | `af_sky` | Kokoro voice ID (see .env for full list) |

### Speaker Verification

| Variable | Default | Notes |
|---|---|---|
| `SPEAKER_THRESHOLD` | `0.55` | Cosine similarity cutoff (0.0–1.0). Raise to be stricter. |
| `SPEAKER_HF_TOKEN` | *(empty)* | Required for first model download from HuggingFace |

### Audio / VAD

| Variable | Default | Notes |
|---|---|---|
| `AUDIO_SAMPLE_RATE` | `16000` | Microphone sample rate in Hz |
| `AUDIO_MAX_DURATION` | `30` | Max recording length in seconds |
| `VAD_AGGRESSIVENESS` | `2` | 0 (least) to 3 (most aggressive silence detection) |
| `VAD_SILENCE_DURATION_MS` | `1000` | Milliseconds of silence that ends a recording |

---

## Supported Languages (Edge-TTS)

English, Tamil, Hindi, Telugu, Kannada, Malayalam, Bengali, Gujarati, Marathi, Urdu, Punjabi, French, Spanish, German, Japanese, Chinese, Korean, Arabic, Portuguese, Italian, Russian, and more. Language is auto-detected from what you say.

---

## Tips

- **Slow first response?** Ollama cold-starts the model on the first request. Subsequent turns are much faster. Run `ollama run qwen3:8b` once to pre-warm it.
- **Too many false rejections?** Lower `SPEAKER_THRESHOLD` (e.g. `0.45`) or re-enroll with cleaner audio samples.
- **Edge-TTS offline?** Set `TTS_ENGINE=kokoro` in `.env` to use the fully offline Kokoro engine (English only).
- **macOS Apple Silicon?** Swap `onnxruntime` for `onnxruntime-silicon` in `requirements.txt` for faster Kokoro inference.
