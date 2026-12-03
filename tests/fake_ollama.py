"""A small stand-in for the Ollama HTTP API, so tests run without Ollama or a model."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    """Serves /api/tags, /api/pull and /api/chat on a free local port.

    Set `models`, `chat_replies`, `pull_lines` or `reject_think` before a test talks to it.
    Every request body sent to /api/chat is kept in `chat_requests`.
    """

    def __init__(self) -> None:
        self.models: list[str] = ["gemma4:e2b"]
        self.chat_replies: list[tuple[int, dict]] = []
        self.pull_lines: list[dict] = [{"status": "pulling manifest"}, {"status": "success"}]
        self.reject_think = False
        self.chat_requests: list[dict] = []
        self.pull_requests: list[dict] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body: bytes, content_type: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _body(self) -> dict:
                length = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(length) or b"{}")

            def do_GET(self):
                if self.path == "/api/tags":
                    data = {"models": [{"name": m} for m in owner.models]}
                    self._send(200, json.dumps(data).encode())
                else:
                    self._send(404, b'{"error": "not found"}')

            def do_POST(self):
                payload = self._body()
                if self.path == "/api/pull":
                    owner.pull_requests.append(payload)
                    lines = b"".join(json.dumps(line).encode() + b"\n" for line in owner.pull_lines)
                    if not any("error" in line for line in owner.pull_lines):
                        owner.models.append(payload.get("model", ""))
                    self._send(200, lines, "application/x-ndjson")
                elif self.path == "/api/chat":
                    owner.chat_requests.append(payload)
                    if owner.reject_think and "think" in payload:
                        self._send(400, b'{"error": "json: unknown field \\"think\\""}')
                        return
                    code, reply = owner.chat_replies.pop(0) if owner.chat_replies else (
                        200, {"message": {"content": "hello world"}, "done_reason": "stop"})
                    self._send(code, json.dumps(reply).encode())
                else:
                    self._send(404, b'{"error": "not found"}')

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def __enter__(self) -> "FakeOllama":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
