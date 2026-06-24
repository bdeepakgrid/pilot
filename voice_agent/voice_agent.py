"""
voice_agent.py
─────────────────────────────────────────────────────────────────────────────
Phase-1 Voice Agent  |  Pipeline: Mic → VAD → Whisper STT → Ollama LLM → TTS → Speaker
                     |  + Speaker verification (wespeaker + SQLite)
─────────────────────────────────────────────────────────────────────────────

Usage
─────
    python voice_agent.py              # interactive mode (default)
    python voice_agent.py --once       # single turn then exit
    python voice_agent.py --text       # text-in / voice-out (no mic needed)
    python voice_agent.py --no-verify  # skip speaker verification (dev mode)

Wake / exit
───────────
    Say "exit", "quit", or "goodbye" to end the session.
    Say "clear history" or "reset" to wipe conversation memory.
"""

from __future__ import annotations

import argparse
import sys
import time

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from config import get_settings
from core import (
    chat,
    record_until_silence,
    reset_conversation,
    speak,
    transcribe,
)
from core.speaker import verify, list_enrolled

console = Console()

_EXIT_PHRASES  = {"exit", "quit", "goodbye", "bye", "stop"}
_RESET_PHRASES = {"clear history", "reset", "forget everything"}


# ── Banner ─────────────────────────────────────────────────────────────────────

def _banner(verify_enabled: bool = True) -> None:
    cfg = get_settings()

    tts_info = (
        f"Edge-TTS [green]multilingual[/green] (auto-detect)"
        if cfg.tts.engine == "edge"
        else f"Kokoro  [green]{cfg.tts.kokoro_voice}[/green] (English-only)"
    )

    enrolled = list_enrolled()
    if not enrolled:
        verify_info = "[yellow]no profiles enrolled[/yellow] – open access"
    else:
        names = ", ".join(p["name"] for p in enrolled)
        verify_info = f"[green]enabled[/green] – {len(enrolled)} profile(s): {names}"

    if not verify_enabled:
        verify_info = "[yellow]disabled[/yellow] (--no-verify)"

    console.print(
        Panel.fit(
            f"[bold cyan]PILOT – Voice Agent[/bold cyan]\n"
            f"STT    : Whisper [green]{cfg.stt.model}[/green] on [green]{cfg.stt.device}[/green]"
            f" (lang: [green]{cfg.stt.language}[/green])\n"
            f"LLM    : Ollama  [green]{cfg.llm.model}[/green] @ {cfg.llm.host}\n"
            f"TTS    : {tts_info} @ {cfg.tts.speed}x\n"
            f"Voice  : {verify_info}",
            title="[bold]Configuration[/bold]",
        )
    )
    console.print("[dim]Say 'exit' or 'quit' to stop. Say 'reset' to clear history.[/dim]\n")


# ── Turn processor ─────────────────────────────────────────────────────────────

def _process_turn(user_text: str) -> bool:
    """
    Run one turn of the pipeline.
    Returns True to keep running, False to exit.
    """
    normalised = user_text.strip().lower()

    if not normalised:
        console.print("[yellow]Nothing heard – try again.[/yellow]")
        return True

    # ── Exit intent ────────────────────────────────────────────────────────────
    if any(normalised == phrase or normalised.startswith(phrase) for phrase in _EXIT_PHRASES):
        speak("Goodbye! Have a great day.")
        return False

    # ── Reset intent ───────────────────────────────────────────────────────────
    if any(phrase in normalised for phrase in _RESET_PHRASES):
        reset_conversation()
        speak("Done. I've cleared our conversation history.")
        return True

    # ── Normal turn ────────────────────────────────────────────────────────────
    console.print(f"\n[bold magenta]You :[/bold magenta] {user_text}")

    t0 = time.monotonic()
    reply = chat(user_text)
    llm_ms = (time.monotonic() - t0) * 1000

    console.print(f"[bold blue]Agent:[/bold blue] {reply}")
    console.print(f"[dim]LLM latency: {llm_ms:.0f} ms[/dim]")

    speak(reply)
    return True


# ── Speaker verification helper ────────────────────────────────────────────────

def _verify_speaker(audio, label: str = "") -> bool:
    """
    Run speaker verification on audio.
    Logs the result and returns True if the speaker is authorised.
    """
    verified, who, score = verify(audio)

    tag = f"[dim]{label}[/dim] " if label else ""
    console.print(f"{tag}[dim]Speaker check → {who} (score: {score:.2f}) "
                  f"{'[green]✔ verified[/green]' if verified else '[red]✘ rejected[/red]'}[/dim]")

    if not verified:
        console.print("[yellow]⚠  Unrecognised voice – ignoring input.[/yellow]")
        speak("Sorry, I don't recognise that voice.")

    return verified


# ── Run modes ──────────────────────────────────────────────────────────────────

def run_interactive(verify_enabled: bool = True) -> None:
    """Main loop – microphone → verify → STT → LLM → TTS → repeat."""
    _banner(verify_enabled)

    while True:
        console.print(Rule(style="dim"))
        try:
            audio = record_until_silence()
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/yellow]")
            speak("Goodbye!")
            break

        # ── Speaker verification ───────────────────────────────────────────────
        if verify_enabled:
            if not _verify_speaker(audio):
                continue                  # unrecognised — loop back, don't process

        user_text = transcribe(audio)
        keep_running = _process_turn(user_text)
        if not keep_running:
            break


def run_once(verify_enabled: bool = True) -> None:
    """Record exactly one turn and exit."""
    _banner(verify_enabled)
    audio = record_until_silence()

    if verify_enabled and not _verify_speaker(audio):
        console.print("[red]Verification failed – exiting.[/red]")
        return

    user_text = transcribe(audio)
    _process_turn(user_text)


def run_text_mode() -> None:
    """Accept typed input; output via TTS. Verification skipped (no audio)."""
    _banner(verify_enabled=False)
    console.print("[dim]Text mode active – verification skipped. Type your message and press Enter.[/dim]\n")

    while True:
        try:
            user_text = console.input("[bold magenta]You :[/bold magenta] ").strip()
        except (KeyboardInterrupt, EOFError):
            speak("Goodbye!")
            break

        if not user_text:
            continue

        keep_running = _process_turn(user_text)
        if not keep_running:
            break


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="PILOT – Phase-1 Voice Agent")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--once",
        action="store_true",
        help="Record a single turn and exit.",
    )
    group.add_argument(
        "--text",
        action="store_true",
        help="Use keyboard input instead of microphone (TTS output still plays).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable speaker verification (useful during development / enrollment).",
    )
    args = parser.parse_args()

    verify_enabled = not args.no_verify

    if args.once:
        run_once(verify_enabled)
    elif args.text:
        run_text_mode()
    else:
        run_interactive(verify_enabled)


if __name__ == "__main__":
    main()