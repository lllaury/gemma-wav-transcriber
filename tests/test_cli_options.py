"""Command-line options, run end to end against the fake Ollama server."""

import json

import numpy as np
import pytest

from gemma_wav_transcriber import cli
from gemma_wav_transcriber.cli import _ts, find_wavs, output_path, render
from gemma_wav_transcriber.audio import Chunk

from .test_audio import tone, write_pcm16


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "call.wav"
    write_pcm16(path, tone(3.0, 16000), 16000)
    return path


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    # Retries sleep 2s, 4s...; skip the wait so tests stay fast.
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)


def test_full_run_through_http(ollama, wav):
    ollama.chat_replies = [(200, {"message": {"content": "Copy that, holding position."}})]
    assert cli.main([str(wav), "--host", ollama.url, "-m", "gemma4:e2b"]) == 0
    assert wav.with_suffix(".txt").read_text(encoding="utf-8") == "Copy that, holding position.\n"


def test_missing_model_with_no_pull(ollama, wav, capsys):
    ollama.models = []
    assert cli.main([str(wav), "--host", ollama.url, "--no-pull"]) == 1
    assert "is not installed" in capsys.readouterr().err
    assert ollama.pull_requests == []


def test_missing_model_is_downloaded(ollama, wav, capsys):
    ollama.models = []
    assert cli.main([str(wav), "--host", ollama.url, "-m", "gemma4:e4b"]) == 0
    assert ollama.pull_requests[0]["model"] == "gemma4:e4b"
    assert "Downloading gemma4:e4b" in capsys.readouterr().out


def test_ollama_not_running(dead_host, wav, capsys):
    assert cli.main([str(wav), "--host", dead_host]) == 1
    assert "Is `ollama serve` running?" in capsys.readouterr().err
    assert not wav.with_suffix(".txt").exists()


def test_server_error_is_retried(ollama, wav):
    ollama.chat_replies = [(500, {"error": "busy"}), (200, {"message": {"content": "second try"}})]
    assert cli.main([str(wav), "--host", ollama.url, "--retries", "1"]) == 0
    assert wav.with_suffix(".txt").read_text(encoding="utf-8").strip() == "second try"


def test_gives_up_after_retries(ollama, wav, capsys):
    ollama.chat_replies = [(500, {"error": "busy"})] * 3
    assert cli.main([str(wav), "--host", ollama.url, "--retries", "2"]) == 1
    assert len(ollama.chat_requests) == 3
    assert "failed" in capsys.readouterr().err


def test_think_false_is_sent_from_the_cli(ollama, wav):
    assert cli.main([str(wav), "--host", ollama.url, "-m", "gemma4:e4b", "--overwrite"]) == 0
    assert ollama.chat_requests[0]["think"] is False


def test_translate_and_show_prompt(ollama, wav, capsys):
    args = [str(wav), "--host", ollama.url, "-l", "es", "--translate-to", "en", "--show-prompt"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "Language: Spanish, translating to English" in out
    prompt = ollama.chat_requests[0]["messages"][0]["content"]
    assert "Translate it faithfully into English" in prompt
    assert prompt in out


def test_custom_prompt_and_no_acronym_rule(ollama, wav):
    args = [str(wav), "--host", ollama.url, "--prompt", "Just the words.", "--no-acronym-rule"]
    assert cli.main(args) == 0
    assert ollama.chat_requests[0]["messages"][0]["content"] == "Just the words."


def test_no_phonetic_keeps_code_words(ollama, wav):
    ollama.chat_replies = [(200, {"message": {"content": "alpha bravo charlie"}})] * 2
    assert cli.main([str(wav), "--host", ollama.url, "--no-phonetic"]) == 0
    assert wav.with_suffix(".txt").read_text(encoding="utf-8").strip() == "alpha bravo charlie"
    assert cli.main([str(wav), "--host", ollama.url, "--overwrite"]) == 0
    assert wav.with_suffix(".txt").read_text(encoding="utf-8").strip() == "ABC"


def test_timestamps_in_txt(ollama, tmp_path):
    write_pcm16(tmp_path / "long.wav", tone(25.0, 16000), 16000)
    assert cli.main([str(tmp_path / "long.wav"), "--host", ollama.url, "-t"]) == 0
    lines = (tmp_path / "long.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "[00:00:00] hello world"
    assert lines[1].startswith("[00:00:1") and lines[1].endswith("hello world")


@pytest.mark.parametrize("seconds", ["0.5", "31"])
def test_chunk_seconds_limits(seconds, wav, capsys):
    assert cli.main([str(wav), "--chunk-seconds", seconds]) == 2
    assert "--chunk-seconds must be between 1 and 30" in capsys.readouterr().err


def test_no_wavs_found(tmp_path, capsys):
    assert cli.main([str(tmp_path)]) == 1
    assert "No .wav files found" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("gemma-transcribe ")


def test_find_wavs_recursive_and_deduplicated(tmp_path, capsys):
    (tmp_path / "sub").mkdir()
    for name in ("a.wav", "B.WAV", "notes.txt", "sub/c.wav"):
        (tmp_path / name).write_bytes(b"x")
    flat = find_wavs([str(tmp_path), str(tmp_path / "a.wav")], recursive=False)
    assert sorted(p.name for p in flat) == ["B.WAV", "a.wav"]
    deep = find_wavs([str(tmp_path)], recursive=True)
    assert sorted(p.name for p in deep) == ["B.WAV", "a.wav", "c.wav"]
    assert find_wavs([str(tmp_path / "missing.wav")], recursive=False) == []
    assert "not found" in capsys.readouterr().err


def test_output_dir_and_path(tmp_path):
    wav = tmp_path / "in" / "x.wav"
    assert output_path(wav, None, "txt") == tmp_path / "in" / "x.txt"
    assert output_path(wav, tmp_path / "out", "srt") == tmp_path / "out" / "x.srt"


def test_timestamp_format():
    assert _ts(0) == "00:00:00.000"
    assert _ts(3725.5, ",") == "01:02:05,500"


def test_render_skips_empty_segments():
    empty = np.zeros(1, dtype=np.float32)
    segments = [(Chunk(0, 0.0, 20.0, empty), "one"), (Chunk(1, 20.0, 40.0, empty), ""), (Chunk(2, 40.0, 45.5, empty), "three")]
    assert render(segments, "txt", False) == "one three\n"
    srt = render(segments, "srt", False)
    assert "2\n00:00:40,000 --> 00:00:45,500\nthree" in srt
    data = json.loads(render(segments, "json", False))
    assert [d["text"] for d in data] == ["one", "three"]
