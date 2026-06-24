"""
enroll_server.py
Flask server that receives audio from the enrollment frontend
and saves voice profiles via core/speaker.py

Run:  python enroll_server.py
      Then open enrollment.html in your browser.
"""
from __future__ import annotations
from flask import send_from_directory

import io
import sys
import tempfile
import subprocess
import numpy as np
import soundfile as sf
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS

sys.path.insert(0, str(Path(__file__).parent))
from core.speaker import enroll

app = Flask(__name__)
CORS(app)  # allows the HTML file to call localhost:5050


@app.route("/")
def index():
    return send_from_directory(Path(__file__).parent, "enrollment.html")

def _webm_to_numpy(webm_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    """Decode webm/opus from browser MediaRecorder → float32 numpy array."""
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        f.write(webm_bytes)
        tmp_path = f.name

    proc = subprocess.run(
        ["ffmpeg", "-i", tmp_path,
         "-f", "s16le", "-ar", str(target_sr), "-ac", "1", "pipe:1"],
        capture_output=True, check=True
    )
    Path(tmp_path).unlink(missing_ok=True)
    audio = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


@app.route("/enroll", methods=["POST"])
def enroll_route():
    name = request.form.get("name", "").strip()
    if not name:
        return jsonify({"status": "error", "message": "Name is required"}), 400

    samples = []
    for i in range(3):
        file = request.files.get(f"sample_{i}")
        if not file:
            return jsonify({"status": "error", "message": f"Missing sample_{i}"}), 400
        audio = _webm_to_numpy(file.read())
        if len(audio) < 1600:  # less than 0.1s — too short
            return jsonify({"status": "error", "message": f"Sample {i+1} too short"}), 400
        samples.append(audio)

    enroll(name, samples)
    return jsonify({"status": "ok", "message": f"Enrolled {name}"})


@app.route("/list", methods=["GET"])
def list_route():
    from core.speaker import list_enrolled
    return jsonify({"enrolled": list_enrolled()})

@app.route("/delete/<slug>", methods=["DELETE"])
def delete_route(slug):
    from core.speaker import delete_profile
    deleted = delete_profile(slug)
    return jsonify({"status": "ok" if deleted else "not_found"})


if __name__ == "__main__":
    app.run(port=5050, debug=False)