"""
core/llm.py
Connects to a local Ollama server and streams responses from any open-source
model (Qwen 3, LLaMA 3, Phi-3, Gemma, etc.).

Pre-requisites
--------------
1. Install Ollama: https://ollama.com/download
2. Pull a model:   ollama pull qwen3:8b
3. Start server:   ollama serve        (runs on http://localhost:11434)
"""

from __future__ import annotations

from typing import Generator

import ollama
from rich.console import Console

from config import get_settings

console = Console()


class ConversationMemory:
    """Holds the rolling message history for multi-turn conversations."""

    def __init__(self, system_prompt: str) -> None:
        self._system = system_prompt
        self._history: list[dict[str, str]] = []

    def add_user(self, text: str) -> None:
        self._history.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self._history.append({"role": "assistant", "content": text})

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self._system}] + self._history

    def clear(self) -> None:
        self._history.clear()


# Module-level singleton memory
_memory: ConversationMemory | None = None


def _get_memory() -> ConversationMemory:
    global _memory
    if _memory is None:
        cfg = get_settings().llm
        _memory = ConversationMemory(cfg.system_prompt)
    return _memory


def chat(user_text: str) -> str:
    """
    Send user_text to the LLM and return the full assistant reply as a string.
    Maintains conversation history across calls.
    """
    cfg = get_settings().llm
    mem = _get_memory()

    mem.add_user(user_text)

    console.print(f"[dim]LLM ({cfg.model}): thinking …[/dim]")

    try:
        response = ollama.chat(
            model=cfg.model,
            messages=mem.messages(),
            options={"num_predict": cfg.max_tokens},
            stream=False,
        )
        reply: str = response["message"]["content"].strip()
    except ollama.ResponseError as exc:
        if "model" in str(exc).lower() and "not found" in str(exc).lower():
            raise RuntimeError(
                f"Ollama model '{cfg.model}' not found. "
                f"Run:  ollama pull {cfg.model}"
            ) from exc
        raise

    mem.add_assistant(reply)
    return reply


def stream_chat(user_text: str) -> Generator[str, None, None]:
    """
    Streaming variant – yields text chunks as they arrive.
    Caller is responsible for accumulating chunks and calling
    memory.add_assistant() with the final concatenated string.
    """
    cfg = get_settings().llm
    mem = _get_memory()
    mem.add_user(user_text)

    full_reply: list[str] = []

    for chunk in ollama.chat(
        model=cfg.model,
        messages=mem.messages(),
        options={"num_predict": cfg.max_tokens},
        stream=True,
    ):
        token: str = chunk["message"]["content"]
        full_reply.append(token)
        yield token

    mem.add_assistant("".join(full_reply))


def reset_conversation() -> None:
    """Wipe the conversation history (keep the system prompt)."""
    _get_memory().clear()
    console.print("[dim]Conversation history cleared.[/dim]")
