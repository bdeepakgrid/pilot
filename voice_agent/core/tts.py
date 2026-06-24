"""
core/tts.py
Multilingual text-to-speech with automatic language detection.

Engines
───────
• edge-tts  (default) – Microsoft Edge neural voices, 40+ languages
                        including Tamil, Hindi, and other Indian languages.
                        Requires internet connection.
• kokoro    (fallback) – Kokoro-ONNX, fully offline, English-only.

The engine auto-selects the best voice based on the detected language
of the text. Set TTS_ENGINE in .env to override.
"""

from __future__ import annotations

import asyncio
import io
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path
import subprocess, struct
import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.console import Console

from config import get_settings

console = Console()

# ── Edge-TTS voice mapping ────────────────────────────────────────────────────
# Maps ISO 639-1 language codes → (female_voice, male_voice)
# Full list: python -m edge_tts --list-voices
_EDGE_VOICES: dict[str, tuple[str, str]] = {
    "en": ("en-US-AriaNeural", "en-US-GuyNeural"),
    "ta": ("ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"),
    "hi": ("hi-IN-SwaraNeural", "hi-IN-MadhurNeural"),
    "te": ("te-IN-ShrutiNeural", "te-IN-MohanNeural"),
    "kn": ("kn-IN-SapnaNeural", "kn-IN-GaganNeural"),
    "ml": ("ml-IN-SobhanaNeural", "ml-IN-MidhunNeural"),
    "bn": ("bn-IN-TanishaaNeural", "bn-IN-BashkarNeural"),
    "gu": ("gu-IN-DhwaniNeural", "gu-IN-NiranjanNeural"),
    "mr": ("mr-IN-AarohiNeural", "mr-IN-ManoharNeural"),
    "ur": ("ur-PK-UzmaNeural", "ur-PK-AsadNeural"),
    "pa": ("pa-IN-OjasNeural", "pa-IN-OjasNeural"),
    "fr": ("fr-FR-DeniseNeural", "fr-FR-HenriNeural"),
    "es": ("es-ES-ElviraNeural", "es-ES-AlvaroNeural"),
    "de": ("de-DE-KatjaNeural", "de-DE-ConradNeural"),
    "ja": ("ja-JP-NanamiNeural", "ja-JP-KeitaNeural"),
    "zh": ("zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"),
    "ko": ("ko-KR-SunHiNeural", "ko-KR-InJoonNeural"),
    "ar": ("ar-SA-ZariyahNeural", "ar-SA-HamedNeural"),
    "pt": ("pt-BR-FranciscaNeural", "pt-BR-AntonioNeural"),
    "it": ("it-IT-ElsaNeural", "it-IT-DiegoNeural"),
    "ru": ("ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"),
}

_DEFAULT_EDGE_VOICE = "en-US-AriaNeural"


# ── Language detection ────────────────────────────────────────────────────────

def _detect_language(text: str) -> str:
    """Detect the language of `text`. Returns ISO 639-1 code (e.g. 'ta', 'en').

    Uses confidence scoring + ASCII heuristic to avoid misdetecting short
    English sentences as other Latin-script languages (e.g. Italian, French).
    """
    try:
        from langdetect import detect_langs, DetectorFactory
        DetectorFactory.seed = 0  # deterministic results

        results = detect_langs(text)
        if not results:
            return "en"

        top = results[0]

        # If top result is confident (>60%), trust it
        if top.prob > 0.6:
            return top.lang

        # For low-confidence Latin-script detections on short text,
        # check if text is mostly ASCII → likely English
        ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
        if ascii_ratio > 0.9:
            return "en"

        return top.lang
    except Exception:
        return "en"  # fallback to English


def _get_edge_voice(lang: str) -> str:
    """Pick the best edge-tts voice for the detected language."""
    # Use female voice (index 0) by default
    voices = _EDGE_VOICES.get(lang)
    if voices:
        return voices[0]
    return _DEFAULT_EDGE_VOICE


# ── Kokoro (offline fallback) ─────────────────────────────────────────────────

_KOKORO_BASE_URL  = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
_KOKORO_CACHE_DIR = Path.home() / ".cache" / "kokoro"
_KOKORO_MODEL     = "kokoro-v1.0.onnx"
_KOKORO_VOICES    = "voices-v1.0.bin"


def _ensure_kokoro_file(filename: str) -> str:
    """Download filename from GitHub Releases if not already cached."""
    _KOKORO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = _KOKORO_CACHE_DIR / filename
    if not dest.exists():
        console.print(f"[cyan]  Downloading {filename} …[/cyan]")
        urllib.request.urlretrieve(f"{_KOKORO_BASE_URL}/{filename}", dest)
    return str(dest)


@lru_cache(maxsize=1)
def _load_kokoro():
    """Download (once) and load the Kokoro ONNX model."""
    from kokoro_onnx import Kokoro
    console.print("[cyan]Loading Kokoro TTS (offline fallback) …[/cyan]")
    model_path  = _ensure_kokoro_file(_KOKORO_MODEL)
    voices_path = _ensure_kokoro_file(_KOKORO_VOICES)
    kokoro = Kokoro(model_path, voices_path)
    console.print("[green]✔  Kokoro TTS loaded.[/green]")
    return kokoro


def _synthesise_kokoro(text: str) -> tuple[np.ndarray, int]:
    """Synthesise with Kokoro (English-only, offline)."""
    cfg = get_settings().tts
    kokoro = _load_kokoro()
    samples, sample_rate = kokoro.create(
        text,
        voice=cfg.kokoro_voice,
        speed=cfg.speed,
        lang=cfg.kokoro_language,
    )
    return samples.astype(np.float32), sample_rate


# ── Edge-TTS (multilingual, primary) ──────────────────────────────────────────

def _edge_rate_str() -> str:
    """Convert speed float to edge-tts rate string like '+10%' or '-20%'."""
    cfg = get_settings().tts
    pct = int((cfg.speed - 1.0) * 100)
    if pct >= 0:
        return f"+{pct}%"
    return f"{pct}%"


def _synthesise_edge(text: str, voice: str) -> tuple[np.ndarray, int]:
    """
    Synthesise with edge-tts. Returns (float32 audio array, sample_rate).
    edge-tts is async, so we run it in an event loop.
    """
    import edge_tts

    async def _generate() -> bytes:
        communicate = edge_tts.Communicate(text, voice, rate=_edge_rate_str())
        buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buffer.write(chunk["data"])
        return buffer.getvalue()

    # Get or create an event loop (handles being called from sync context)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already in an async context – run in a new thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            mp3_bytes = pool.submit(asyncio.run, _generate()).result()
    else:
        mp3_bytes = asyncio.run(_generate())

    if not mp3_bytes:
        raise RuntimeError("edge-tts returned empty audio")

    # Decode MP3 → raw 16-bit PCM via ffmpeg, then convert to float32
    proc = subprocess.run(
        [
            "ffmpeg", "-i", "pipe:0",
            "-f", "s16le",    # raw signed 16-bit little-endian PCM
            "-ar", "24000",   # edge-tts outputs 24 kHz
            "-ac", "1",       # mono
            "pipe:1",
        ],
        input=mp3_bytes,
        capture_output=True,
        check=True,
    )

    audio = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, 24000


# ── Public API ────────────────────────────────────────────────────────────────

def synthesise(text: str) -> tuple[np.ndarray, int]:
    """
    Convert text → (float32 audio array, sample_rate).
    Automatically detects language and picks the right engine/voice.
    """
    cfg = get_settings().tts
    engine = cfg.engine.lower()

    if engine == "kokoro":
        # Force Kokoro (English-only, offline)
        return _synthesise_kokoro(text)

    # Default: edge-tts with auto language detection
    lang = _detect_language(text)
    voice = _get_edge_voice(lang)

    console.print(f"[dim]Language detected: {lang} → voice: {voice}[/dim]")

    try:
        return _synthesise_edge(text, voice)
    except Exception as exc:
        # Fallback to Kokoro if edge-tts fails (e.g. no internet)
        console.print(f"[yellow]⚠  edge-tts failed ({exc}), falling back to Kokoro …[/yellow]")
        return _synthesise_kokoro(text)


def speak(text: str) -> None:
    """Synthesise text and play through the default output device (blocking)."""
    if not text.strip():
        return

    console.print(f"[bold blue]🔊  TTS:[/bold blue] {text}")
    audio, sample_rate = synthesise(text)

    sd.play(audio, samplerate=sample_rate)
    sd.wait()


def save_to_file(text: str, output_path: str | Path) -> Path:
    """Synthesise text and write to a WAV file. Returns the path."""
    output_path = Path(output_path)
    audio, sample_rate = synthesise(text)
    sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
    return output_path