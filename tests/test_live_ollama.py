"""Optional checks against a real Ollama with a real Gemma model (skipped by default).

Run them with Ollama running and the model pulled:
    GEMMA_LIVE=1 python -m pytest tests/test_live_ollama.py -v           (macOS/Linux)
    set GEMMA_LIVE=1 && python -m pytest tests/test_live_ollama.py -v    (Windows cmd)

GEMMA_MODEL picks the model (default gemma4:e2b). GEMMA_LIVE_WAV can point at a .wav with
clear speech; the transcript must then come back non-empty.
"""

import os
from pathlib import Path

import pytest

from gemma_wav_transcriber import cli
from gemma_wav_transcriber.audio import load_for_model, split_chunks, to_wav_bytes
from gemma_wav_transcriber.ollama_client import DEFAULT_HOST, OllamaClient

from .test_audio import tone

pytestmark = pytest.mark.skipif(os.environ.get("GEMMA_LIVE") != "1", reason="set GEMMA_LIVE=1 to run")

MODEL = os.environ.get("GEMMA_MODEL", "gemma4:e2b")
HOST = os.environ.get("OLLAMA_HOST_URL", DEFAULT_HOST)


def test_model_is_installed():
    client = OllamaClient(HOST)
    assert client.has_model(MODEL), f"run: ollama pull {MODEL}"


def test_model_accepts_audio():
    client = OllamaClient(HOST)
    text = client.transcribe_wav(MODEL, to_wav_bytes(tone(2.0, 16000)))
    # A plain tone has no words, so any answer (even empty) is fine; it just must not error.
    assert isinstance(text, str)


@pytest.mark.skipif(not os.environ.get("GEMMA_LIVE_WAV"), reason="set GEMMA_LIVE_WAV to a speech .wav")
def test_speech_is_transcribed(tmp_path):
    wav = Path(os.environ["GEMMA_LIVE_WAV"])
    assert split_chunks(load_for_model(wav)), "the file has no audible speech"
    out = tmp_path / "out"
    assert cli.main([str(wav), "-m", MODEL, "--host", HOST, "-o", str(out), "--no-pull"]) == 0
    text = (out / (wav.stem + ".txt")).read_text(encoding="utf-8").strip()
    assert text, "the model returned an empty transcript"
