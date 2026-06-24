"""
core/stt.py
Speech-to-text using faster-whisper (CTranslate2 backend).
Runs fully locally – no API keys required.
"""

from __future__ import annotations

import io
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from rich.console import Console

from config import get_settings

console = Console()


@lru_cache(maxsize=1)
def _load_model() -> WhisperModel:
    cfg = get_settings().stt
    console.print(
        f"[cyan]Loading Whisper '{cfg.model}' on {cfg.device} ({cfg.compute_type}) …[/cyan]"
    )
    model = WhisperModel(
        cfg.model,
        device=cfg.device,
        compute_type=cfg.compute_type,
    )
    console.print("[green]✔  Whisper loaded.[/green]")
    return model


def transcribe(audio: np.ndarray | bytes | str | Path) -> str:
    """
    Transcribe audio to text.

    Parameters
    ----------
    audio:
        • numpy float32 array  – most common path from recorder.py
        • bytes                – raw WAV bytes
        • str / Path           – path to an audio file on disk

    Returns
    -------
    Transcribed text, stripped of leading/trailing whitespace.
    """
    cfg = get_settings().stt
    model = _load_model()

    # ── Normalise input to a file path or buffer ───────────────────────────────
    if isinstance(audio, np.ndarray):
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, audio, get_settings().audio.sample_rate, subtype="PCM_16")
        audio_source: str | Path = tmp.name
    elif isinstance(audio, bytes):
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.write(audio)
        tmp.flush()
        audio_source = tmp.name
    else:
        audio_source = audio  # already a path

    language = None if cfg.language.lower() == "auto" else cfg.language

    segments, info = model.transcribe(
        str(audio_source),
        language=language,
        beam_size=5,
        vad_filter=True,              # built-in VAD to skip pure silence
        vad_parameters={"min_silence_duration_ms": 500},
    )

    transcript = " ".join(seg.text for seg in segments).strip()

    if not transcript:
        console.print("[yellow]⚠  No speech detected in audio.[/yellow]")

    return transcript
