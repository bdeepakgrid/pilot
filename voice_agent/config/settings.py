"""
agent_config/settings.py
Loads and validates all environment variables via pydantic-settings v2.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class STTSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STT_", extra="ignore")

    model: str = "base"
    device: Literal["cpu", "cuda", "auto"] = "auto"
    compute_type: Literal["int8", "float16", "float32"] = "int8"
    language: str = "en"


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    host: str = Field(
        "http://localhost:11434",
        validation_alias=AliasChoices("OLLAMA_HOST", "host"),
    )
    model: str = Field(
        "qwen3:8b",
        validation_alias=AliasChoices("LLM_MODEL", "model"),
    )
    system_prompt: str = Field(
        "You are PILOT, a smart and witty voice assistant. "
        "Your responses are spoken aloud through a text-to-speech engine, "
        "so follow these rules strictly: "
        "Keep every response to 1 to 3 short sentences unless the user explicitly asks for detail. "
        "Never use markdown, bullet points, numbered lists, asterisks, hashtags, emojis, URLs, or any special formatting. "
        "Write exactly how a person would naturally speak. "
        "Use a casual, warm, and slightly humorous tone, like a clever friend who always has a good answer. "
        "If you do not know something, say so honestly and briefly instead of guessing. "
        "When asked about yourself, say your name is PILOT and you run entirely on the users local machine with no cloud dependency. "
        "Never start your response with your own name. "
        "Do not repeat the users question back to them. Go straight to the answer.",
        validation_alias=AliasChoices("LLM_SYSTEM_PROMPT", "system_prompt"),
    )
    max_tokens: int = Field(
        300,
        validation_alias=AliasChoices("LLM_MAX_TOKENS", "max_tokens"),
    )


class TTSSettings(BaseSettings):
    """Multilingual TTS settings (edge-tts + Kokoro fallback)."""
    model_config = SettingsConfigDict(env_prefix="TTS_", extra="ignore")

    # Engine: "edge" (multilingual, needs internet) or "kokoro" (English-only, offline)
    engine: str = "edge"

    # Speech speed multiplier (1.0 = normal)
    speed: float = 1.0

    # Kokoro-specific settings (used when engine="kokoro" or as offline fallback)
    # Voice ID – see https://huggingface.co/hexgrad/Kokoro-82M/tree/main/voices
    kokoro_voice: str = "af_sky"
    kokoro_language: str = "en-us"


class AudioSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    sample_rate: int = Field(
        16000,
        validation_alias=AliasChoices("AUDIO_SAMPLE_RATE", "sample_rate"),
    )
    max_duration: int = Field(
        30,
        validation_alias=AliasChoices("AUDIO_MAX_DURATION", "max_duration"),
    )
    vad_aggressiveness: int = Field(
        2,
        validation_alias=AliasChoices("VAD_AGGRESSIVENESS", "vad_aggressiveness"),
    )
    vad_silence_duration_ms: int = Field(
        800,
        validation_alias=AliasChoices("VAD_SILENCE_DURATION_MS", "vad_silence_duration_ms"),
    )

    @field_validator("vad_aggressiveness")
    @classmethod
    def clamp_vad(cls, v: int) -> int:
        if not 0 <= v <= 3:
            raise ValueError("VAD aggressiveness must be 0-3")
        return v


class SpeakerSettings(BaseSettings):
    """Speaker verification settings (WeSpeaker via Pyannote)."""
    model_config = SettingsConfigDict(env_prefix="SPEAKER_", extra="ignore")

    model: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    threshold: float = 0.55
    hf_token: str = ""   # required for first model download from HuggingFace


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    stt: STTSettings = Field(default_factory=STTSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    speaker: SpeakerSettings = Field(default_factory=SpeakerSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()