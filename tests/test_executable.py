"""Smoke tests for a built executable (skipped until one exists).

Build it first (see README), then run:
    python -m pytest tests/test_executable.py
It looks in dist/ by default; set GEMMA_EXE to test an executable somewhere else.
"""

import os
import subprocess
from pathlib import Path

import pytest

from .test_audio import tone, write_pcm16

ROOT = Path(__file__).resolve().parent.parent


def find_exe():
    if os.environ.get("GEMMA_EXE"):
        return Path(os.environ["GEMMA_EXE"])
    found = sorted(p for p in (ROOT / "dist").glob("gemma-transcribe*") if p.is_file())
    return found[0] if found else None


EXE = find_exe()
if EXE is None and os.environ.get("GEMMA_REQUIRE_EXE"):
    raise RuntimeError("GEMMA_REQUIRE_EXE is set but no executable was found in dist/")
pytestmark = pytest.mark.skipif(EXE is None, reason="no executable in dist/ (or set GEMMA_EXE)")


def run(*args):
    return subprocess.run([str(EXE), *map(str, args)], capture_output=True, text=True, timeout=120)


def test_version():
    result = run("--version")
    assert result.returncode == 0
    assert result.stdout.startswith("gemma-transcribe ")


def test_transcribes_with_fake_ollama(ollama, tmp_path):
    wav = tmp_path / "a.wav"
    write_pcm16(wav, tone(3.0, 16000), 16000)
    result = run(wav, "--host", ollama.url)
    assert result.returncode == 0, result.stderr
    assert wav.with_suffix(".txt").read_text(encoding="utf-8").strip() == "hello world"
    assert ollama.chat_requests[0]["think"] is False


def test_reports_ollama_not_running(dead_host, tmp_path):
    wav = tmp_path / "a.wav"
    write_pcm16(wav, tone(3.0, 16000), 16000)
    result = run(wav, "--host", dead_host)
    assert result.returncode == 1
    assert "Could not reach Ollama" in result.stderr
