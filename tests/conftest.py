import socket

import pytest

from .fake_ollama import FakeOllama


@pytest.fixture
def ollama():
    """A fake Ollama server on a free local port; its address is `ollama.url`."""
    with FakeOllama() as server:
        yield server


@pytest.fixture
def dead_host():
    """An address where nothing is listening."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"
