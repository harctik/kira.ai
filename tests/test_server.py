"""Tests for the protections of the local web bridge."""

import os
import sys
import json
import threading
import http.client

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import server  # noqa: E402


@pytest.fixture
def shell_calls(monkeypatch):
    """Replace the shell tool so no test runs a command through the server."""
    calls = []

    def fake_shell(command):
        calls.append(command)
        return "<img src=x onerror=alert(1)>"

    monkeypatch.setattr(server.LaptopTools, "execute_shell", staticmethod(fake_shell))
    monkeypatch.setattr(server.LaptopTools, "get_system_status", staticmethod(lambda: {"os": "test"}))
    return calls


@pytest.fixture
def start(tmp_path, shell_calls):
    running = []

    def _start(enable_actions=False):
        httpd = server.KiraServer(0, enable_actions, memory_dir=str(tmp_path / "memory"))
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        running.append((httpd, thread))
        return httpd

    yield _start
    for httpd, thread in running:
        httpd.shutdown()
        httpd.server_close()
        thread.join(5)


def request(httpd, method="POST", path="/api/chat", body=None, headers=None):
    """Send a raw request. A header value of None leaves that header out."""
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    all_headers = {"Host": f"127.0.0.1:{port}"}
    if method == "POST":
        all_headers["Content-Type"] = "application/json"
        body = body if body is not None else b'{"message": "hello"}'
        all_headers["Content-Length"] = str(len(body))
    all_headers.update(headers or {})
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    for name, value in all_headers.items():
        if value is not None:
            conn.putheader(name, value)
    conn.endheaders(body or None)
    response = conn.getresponse()
    data = response.read().decode("utf-8")
    conn.close()
    return response, data


def chat(httpd, message, headers=None):
    response, data = request(httpd, body=json.dumps({"message": message}).encode(), headers=headers)
    return response.status, json.loads(data)


def test_binds_loopback_and_actions_off_by_default(start):
    httpd = start()
    assert httpd.server_address[0] == "127.0.0.1"
    assert httpd.token is None


@pytest.mark.parametrize("host", ["evil.example", "evil.example:{port}", "192.168.1.5:{port}",
                                  "127.0.0.1.evil.example:{port}", "localhost:1", None])
@pytest.mark.parametrize("method,path", [("GET", "/"), ("GET", "/api/status"), ("POST", "/api/chat")])
def test_rejects_non_local_host(start, host, method, path):
    httpd = start()
    if host:
        host = host.format(port=httpd.server_address[1])
    response, _ = request(httpd, method, path, headers={"Host": host})
    assert response.status == 403


def test_accepts_localhost_and_same_origin(start):
    httpd = start()
    host = f"localhost:{httpd.server_address[1]}"
    status, _ = chat(httpd, "hello", {"Host": host, "Origin": f"http://{host}"})
    assert status == 200


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"},
    {"Origin": "null"},
    {"Origin": "http://127.0.0.1:1"},
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},
])
def test_rejects_cross_origin(start, shell_calls, headers):
    httpd = start(enable_actions=True)
    headers = dict(headers, **{server.TOKEN_HEADER: httpd.token})
    status, _ = chat(httpd, "run: whoami", headers)
    assert status == 403
    assert shell_calls == []


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded",
                                          "multipart/form-data", None])
def test_requires_json_content_type(start, content_type):
    response, _ = request(start(), headers={"Content-Type": content_type})
    assert response.status == 415


def test_json_content_type_with_charset_is_accepted(start):
    response, _ = request(start(), headers={"Content-Type": "application/json; charset=utf-8"})
    assert response.status == 200


def test_body_size_is_capped(start):
    # Only the header is oversized; the server must refuse without waiting for the body.
    response, _ = request(start(), body=b"", headers={"Content-Length": str(server.MAX_BODY_BYTES + 1)})
    assert response.status == 413


@pytest.mark.parametrize("length", [None, "-1", "abc"])
def test_bad_content_length(start, length):
    response, _ = request(start(), body=b"", headers={"Content-Length": length})
    assert response.status == 411


@pytest.mark.parametrize("body", [b"{not json", b"", b"[1]", b"null", b'"x"', b"{}",
                                  b'{"message": 5}', b"\xff\xfe", b"[" * 60000],
                         ids=["syntax", "empty", "list", "null", "string", "no-message",
                              "number", "not-utf8", "deeply-nested"])
def test_bad_json_is_400(start, body):
    httpd = start()
    response, _ = request(httpd, body=body)
    assert response.status == 400
    assert request(httpd)[0].status == 200  # server is still alive


@pytest.mark.parametrize("message", ["run: whoami", "RUN: whoami", "consolidate memory", "evolve"])
def test_actions_are_off_by_default(start, shell_calls, message, tmp_path):
    status, data = chat(start(), message, {server.TOKEN_HEADER: "anything"})
    assert status == 403
    assert "--enable-actions" in data["reply"]
    assert shell_calls == []
    assert not (tmp_path / "memory" / "evolution_notes.md").exists()


@pytest.mark.parametrize("sent", [None, "", "wrong", "café"])
def test_actions_need_the_token(start, shell_calls, sent):
    httpd = start(enable_actions=True)
    status, _ = chat(httpd, "run: whoami", {server.TOKEN_HEADER: sent})
    assert status == 403
    assert shell_calls == []


def test_actions_run_with_the_token(start, shell_calls, tmp_path):
    httpd = start(enable_actions=True)
    auth = {server.TOKEN_HEADER: httpd.token}
    status, data = chat(httpd, "run: dir", auth)
    assert status == 200
    assert shell_calls == ["dir"]  # "run:" wins over the "dir" keyword
    assert data["tool_output"] == "<img src=x onerror=alert(1)>"
    assert chat(httpd, "consolidate memory", auth)[0] == 200
    assert (tmp_path / "memory" / "evolution_notes.md").exists()


def test_token_is_random_and_not_served(start):
    first, second = start(enable_actions=True), start(enable_actions=True)
    assert first.token != second.token and len(first.token) >= 32
    for path in ("/", "/api/status"):
        response, body = request(first, "GET", path)
        assert response.status == 200
        assert first.token not in body


def test_routing_uses_whole_words(start):
    httpd = start()
    for message in ("write a program", "show the directory tree", "scrum notes", "cpus"):
        status, data = chat(httpd, message)
        assert status == 200 and data["tool_output"] is None, message
    assert '"os": "test"' in chat(httpd, "how much RAM is free?")[1]["tool_output"]


def test_ui_renders_text_only_and_sets_csp(start):
    response, page = request(start(), "GET", "/")
    assert "innerHTML" not in page and "textContent" in page
    assert "__NONCE__" not in page and "__MODE__" not in page
    csp = response.getheader("Content-Security-Policy")
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp


def test_page_script_is_valid_javascript(tmp_path):
    """The script embedded in the page must parse; a bad escape would leave the page inert."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    page = server.HTML_UI.replace("__NONCE__", "n").replace("__MODE__", "actions off")
    page = page.replace("__MARK__", server.MARK).replace("__FONTS__", "").replace("__ROUTES__", "[]")
    script = re.search(r"<script nonce=\"n\">(.*?)</script>", page, re.S).group(1)
    path = tmp_path / "page.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
