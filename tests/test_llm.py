import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from satquery.llm import NullLLM, OpenAICompatibleLLM, load_llm


@pytest.fixture
def server():
    """A local HTTP server that answers like /v1/chat/completions and keeps the last request."""
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {"choices": [{"message": {"content": "<think>hm</think>A short answer."}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", seen
    httpd.shutdown()


def test_openai_compatible_backend(server, monkeypatch):
    url, seen = server
    monkeypatch.setenv("SATQUERY_TEST_KEY", "secret")
    llm = OpenAICompatibleLLM(url, "my-model", "SATQUERY_TEST_KEY", timeout_s=5, max_new_tokens=50)
    assert llm.generate("rules", "data") == "A short answer."
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "my-model" and seen["body"]["max_tokens"] == 50
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]


def test_backend_selection(cfg):
    assert isinstance(load_llm(cfg["llm"]), NullLLM)
    assert isinstance(load_llm({**cfg["llm"], "backend": "openai_compatible"}), OpenAICompatibleLLM)
    with pytest.raises(ValueError, match="unknown llm.backend"):
        load_llm({**cfg["llm"], "backend": "langchain"})
