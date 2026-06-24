"""
core/recorder.py
Captures microphone input and stops automatically when the user stops speaking,
using WebRTC VAD to detect silence.
"""

from __future__ import annotations

import collections
import io
import time
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
import webrtcvad
from rich.console import Console

from config import get_settings

console = Console()
_cfg = get_settings().audio

# VAD only accepts 10, 20, or 30 ms frames at 8/16/32 kHz
_FRAME_MS = 30
_FRAME_SAMPLES = int(_cfg.sample_rate * _FRAME_MS / 1000)
_FRAME_BYTES = _FRAME_SAMPLES * 2  # 16-bit PCM → 2 bytes per sample


def _audio_to_bytes(frame: np.ndarray) -> bytes:
    """Convert float32 numpy array → int16 PCM bytes for VAD."""
    return (frame * 32767).astype(np.int16).tobytes()


def record_until_silence(
    *,
    aggressiveness: Optional[int] = None,
    silence_duration_ms: Optional[int] = None,
    max_duration_s: Optional[int] = None,
) -> np.ndarray:
    aggressiveness = aggressiveness if aggressiveness is not None else _cfg.vad_aggressiveness
    silence_duration_ms = silence_duration_ms or _cfg.vad_silence_duration_ms
    max_duration_s = max_duration_s or _cfg.max_duration

    vad = webrtcvad.Vad(aggressiveness)

    num_silent_frames = silence_duration_ms // _FRAME_MS   # e.g. 33 for 1000ms
    num_onset_frames  = max(5, num_silent_frames // 6)     # e.g. 5 frames (~150ms)
    onset_ring = collections.deque(maxlen=num_onset_frames)

    recorded_frames: list[np.ndarray] = []
    triggered = False
    consecutive_silence = 0
    start_time = time.monotonic()

    console.print("[bold green]🎙  Listening …[/bold green]  (speak now, pause to stop)")

    with sd.InputStream(
        samplerate=_cfg.sample_rate,
        channels=1,
        dtype="float32",
        blocksize=_FRAME_SAMPLES,
    ) as stream:
        while True:
            if time.monotonic() - start_time > max_duration_s:
                console.print("[yellow]⏱  Max recording duration reached.[/yellow]")
                break

            raw, _ = stream.read(_FRAME_SAMPLES)
            frame = raw.flatten()

            is_speech = vad.is_speech(_audio_to_bytes(frame), _cfg.sample_rate)

            if not triggered:
                onset_ring.append((frame, is_speech))
                num_voiced = sum(1 for _, v in onset_ring if v)
                if num_voiced > 0.5 * onset_ring.maxlen:
                    triggered = True
                    recorded_frames.extend(f for f, _ in onset_ring)
                    onset_ring.clear()
                    consecutive_silence = 0
                    console.print("[dim]  Speech detected …[/dim]")
            else:
                recorded_frames.append(frame)

                if is_speech:
                    consecutive_silence = 0
                else:
                    consecutive_silence += 1

                if consecutive_silence >= num_silent_frames:
                    console.print("[dim]  Silence detected – stopping.[/dim]")
                    break

    if not recorded_frames:
        return np.zeros(0, dtype=np.float32)

    return np.concatenate(recorded_frames)


def array_to_wav_bytes(audio: np.ndarray, sample_rate: int | None = None) -> bytes:
    """Encode a float32 numpy array as in-memory WAV bytes."""
    sample_rate = sample_rate or _cfg.sample_rate
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()
