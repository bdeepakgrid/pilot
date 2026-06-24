"""
core/speaker.py
Speaker verification with SQLite backing.
Uses WeSpeaker ResNet34-LM (via pyannote.audio) for speaker embeddings.
Stores voice embeddings and a full verification log.
"""
from __future__ import annotations

import sqlite3
import numpy as np
import torch
from datetime import datetime, timezone
from pathlib import Path
from pyannote.audio import Model, Inference
from rich.console import Console

from config import get_settings

console = Console()

_DB_DIR  = Path.home() / ".pilot"
_DB_DIR.mkdir(parents=True, exist_ok=True)
_DB_PATH = _DB_DIR / "pilot.db"

_inference: Inference | None = None


# ── Database setup ─────────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS profiles (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                name         TEXT NOT NULL UNIQUE,
                slug         TEXT NOT NULL UNIQUE,
                enrolled_at  TEXT NOT NULL,
                sample_count INTEGER DEFAULT 3,
                embedding    BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS verification_log (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                checked_at   TEXT NOT NULL,
                matched_slug TEXT,
                score        REAL NOT NULL,
                verified     INTEGER NOT NULL
            );
        """)


_init_db()


# ── Encoder ───────────────────────────────────────────────────────────────────

def _get_inference() -> Inference:
    """Lazy-load the WeSpeaker embedding model (via pyannote)."""
    global _inference
    if _inference is None:
        cfg = get_settings().speaker
        console.print("[cyan]Loading speaker encoder (WeSpeaker ResNet34-LM) …[/cyan]")

        hf_token = cfg.hf_token if cfg.hf_token else None
        model = Model.from_pretrained(cfg.model, use_auth_token=hf_token)
        _inference = Inference(model, window="whole")

        console.print("[green]✔  Speaker encoder loaded.[/green]")
    return _inference


def _embed(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Compute a speaker embedding from a raw audio numpy array."""
    inference = _get_inference()
    waveform = torch.from_numpy(audio).float().unsqueeze(0)   # shape (1, N)
    embedding = inference({"waveform": waveform, "sample_rate": sample_rate})
    return embedding.flatten()


# ── Public API ────────────────────────────────────────────────────────────────

def enroll(name: str, samples: list[np.ndarray], sample_rate: int = 16000) -> None:
    """Compute mean embedding from samples and store in DB."""
    embeddings = [_embed(s, sample_rate) for s in samples]
    mean_emb = np.mean(embeddings, axis=0)
    mean_emb /= np.linalg.norm(mean_emb)          # unit vector

    slug = name.lower().replace(" ", "_")
    emb_bytes = mean_emb.astype(np.float32).tobytes()
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        conn.execute("""
            INSERT INTO profiles (name, slug, enrolled_at, sample_count, embedding)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                name=excluded.name,
                enrolled_at=excluded.enrolled_at,
                sample_count=excluded.sample_count,
                embedding=excluded.embedding
        """, (name, slug, now, len(samples), emb_bytes))

    console.print(f"[green]✔  Voice profile saved for '{name}' in {_DB_PATH}[/green]")


def list_enrolled() -> list[dict]:
    """Return all enrolled profiles as a list of dicts."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, name, slug, enrolled_at, sample_count FROM profiles ORDER BY enrolled_at"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_profile(slug: str) -> bool:
    """Delete a profile by slug. Returns True if deleted."""
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM profiles WHERE slug = ?", (slug,))
        return cur.rowcount > 0


def verify(audio: np.ndarray, sample_rate: int = 16000) -> tuple[bool, str, float]:
    """
    Compare audio against all enrolled profiles.
    Returns (is_verified, matched_name, best_score).
    Logs every attempt to verification_log.
    """
    cfg = get_settings().speaker

    with _get_conn() as conn:
        rows = conn.execute("SELECT slug, embedding FROM profiles").fetchall()

    if not rows:
        return True, "unknown", 1.0   # no profiles yet — open access

    embedding = _embed(audio, sample_rate)
    embedding /= np.linalg.norm(embedding)

    best_slug, best_score = "", 0.0
    for row in rows:
        stored = np.frombuffer(row["embedding"], dtype=np.float32)
        score  = float(np.dot(embedding, stored))
        if score > best_score:
            best_score = score
            best_slug  = row["slug"]

    verified = best_score >= cfg.threshold
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        conn.execute("""
            INSERT INTO verification_log (checked_at, matched_slug, score, verified)
            VALUES (?, ?, ?, ?)
        """, (now, best_slug if verified else None, best_score, int(verified)))

    return verified, best_slug, best_score


def get_verification_log(limit: int = 50) -> list[dict]:
    """Fetch recent verification attempts."""
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT checked_at, matched_slug, score, verified
            FROM verification_log
            ORDER BY id DESC LIMIT ?
        """, (limit,)).fetchall()
    return [dict(r) for r in rows]