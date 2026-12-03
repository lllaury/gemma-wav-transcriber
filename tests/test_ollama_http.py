"""OllamaClient talking real HTTP to a fake Ollama server."""

import base64

import pytest

from gemma_wav_transcriber.ollama_client import OllamaClient, OllamaError


def test_list_and_has_model(ollama):
    ollama.models = ["gemma4:e2b", "llama3:latest"]
    client = OllamaClient(ollama.url + "/")
    assert client.list_models() == ["gemma4:e2b", "llama3:latest"]
    assert client.has_model("gemma4:e2b")
    # A name without a tag means ":latest", like the Ollama CLI.
    assert client.has_model("llama3")
    assert not client.has_model("gemma4:e4b")


def test_transcribe_sends_audio_prompt_and_options(ollama):
    ollama.chat_replies = [(200, {"message": {"content": "  Alpha team, move.  "}, "done_reason": "stop"})]
    client = OllamaClient(ollama.url)
    text = client.transcribe_wav("gemma4:e4b", b"RIFF1234", prompt="Write it down.", num_ctx=4096)
    assert text == "Alpha team, move."
    assert client.empty_reason == ""

    sent = ollama.chat_requests[0]
    assert sent["model"] == "gemma4:e4b"
    assert sent["stream"] is False
    assert sent["think"] is False
    assert sent["options"] == {"temperature": 0.0, "num_ctx": 4096}
    message = sent["messages"][0]
    assert message["content"] == "Write it down."
    assert base64.b64decode(message["images"][0]) == b"RIFF1234"


def test_old_server_that_rejects_think(ollama):
    ollama.reject_think = True
    client = OllamaClient(ollama.url)
    assert client.transcribe_wav("gemma4:e2b", b"RIFF") == "hello world"
    assert client.transcribe_wav("gemma4:e2b", b"RIFF") == "hello world"
    # First request is rejected, then the field is never sent again.
    assert ["think" in r for r in ollama.chat_requests] == [True, False, False]
    assert client.send_think is False


def test_http_error_message_is_passed_on(ollama):
    ollama.chat_replies = [(500, {"error": "model runner crashed"})]
    with pytest.raises(OllamaError, match="HTTP 500: model runner crashed"):
        OllamaClient(ollama.url).transcribe_wav("gemma4:e2b", b"RIFF")


def test_error_in_a_200_reply(ollama):
    ollama.chat_replies = [(200, {"error": "this model does not support audio"})]
    with pytest.raises(OllamaError, match="does not support audio"):
        OllamaClient(ollama.url).transcribe_wav("gemma4:e2b", b"RIFF")


def test_empty_reply_reasons(ollama):
    ollama.chat_replies = [
        (200, {"message": {"content": ""}, "done_reason": "length", "prompt_eval_count": 900, "eval_count": 0}),
    ]
    client = OllamaClient(ollama.url)
    assert client.transcribe_wav("gemma4:e4b", b"RIFF") == ""
    assert "stopped early (length)" in client.empty_reason
    assert "900 input tokens, 0 output tokens" in client.empty_reason


def test_unreachable_server(dead_host):
    client = OllamaClient(dead_host, timeout=2)
    with pytest.raises(OllamaError, match="Could not reach Ollama"):
        client.list_models()


def test_pull_reports_status_and_errors(ollama):
    seen = []
    client = OllamaClient(ollama.url)
    client.pull("gemma4:e4b", seen.append)
    assert seen == ["pulling manifest", "success"]
    assert ollama.pull_requests[0] == {"model": "gemma4:e4b", "stream": True}

    ollama.pull_lines = [{"status": "pulling manifest"}, {"error": "file does not exist"}]
    with pytest.raises(OllamaError, match="file does not exist"):
        client.pull("not-a-model")
