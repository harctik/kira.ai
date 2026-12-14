"""
server.py - Kira local web bridge
A small chat page for the laptop tools, served on 127.0.0.1 only. Messages are
matched against keywords; no language model is involved.
The HTTP layer uses the standard library. The status tool (tools.py) needs psutil.

Actions that change something (shell commands, memory consolidation) are off
unless the server is started with --enable-actions. Even then each action needs
the random per-run token that is part of the URL printed at startup.
"""

import re
import json
import hmac
import secrets
import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler
from console import use_utf8
from tools import LaptopTools
from evolution import EvolutionEngine

HOST = "127.0.0.1"
LOCAL_NAMES = ("127.0.0.1", "localhost", "[::1]")
MAX_BODY_BYTES = 64 * 1024
TOKEN_HEADER = "X-Kira-Token"

STATUS_RE = re.compile(r"\b(status|battery|cpu|ram)\b")
FILES_RE = re.compile(r"\b(list files|show files|dir)\b")
MEMORY_RE = re.compile(r"\b(consolidate memory|evolve)\b")


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kira local bridge</title>
<link rel="icon" href="data:,">
<style nonce="__NONCE__">
  :root {
    --neon: #ccff00;
    --bg: #000;
    --panel: #0c0d09;
    --line: #25281a;
    --text: #ecefe2;
    --dim: #9a9e8c;
    --wide: "Archivo", "Segoe UI", system-ui, sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font: 400 15px/1.5 var(--wide); display: flex; flex-direction: column; height: 100vh; height: 100dvh; overflow: hidden; }
  header { border-bottom: 1px solid var(--line); padding: 14px 16px; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  .brand { display: flex; align-items: center; gap: 10px; font-size: 21px; font-weight: 800; }
  .brand svg { width: 26px; height: auto; }
  .mode { font: 500 12px/1 var(--mono); border: 1px solid var(--neon); color: var(--neon); padding: 7px 10px; }
  .quick-bar { display: flex; gap: 8px; padding: 10px 16px; overflow-x: auto; border-bottom: 1px solid var(--line); }
  .quick-bar button { font: 500 12px/1 var(--mono); background: var(--panel); border: 1px solid var(--line); color: var(--dim); padding: 9px 12px; white-space: nowrap; cursor: pointer; }
  .quick-bar button:hover { color: var(--neon); border-color: var(--neon); }
  #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  .message { max-width: min(85%, 760px); padding: 11px 14px; overflow-wrap: anywhere; white-space: pre-wrap; }
  .user { align-self: flex-end; background: var(--neon); color: #000; }
  .bot { align-self: flex-start; background: var(--panel); border: 1px solid var(--line); border-left: 3px solid var(--neon); }
  .tool-output { font: 400 13px/1.6 var(--mono); background: #000; border: 1px solid var(--line); padding: 10px; margin-top: 8px; overflow-x: auto; white-space: pre-wrap; }
  form { border-top: 1px solid var(--line); padding: 12px 16px; display: flex; gap: 8px; }
  input { flex: 1; min-width: 0; background: var(--panel); border: 1px solid var(--line); color: var(--text); padding: 13px 14px; font: 400 16px var(--wide); }
  form button { background: var(--neon); color: #000; border: 1px solid var(--neon); padding: 12px 20px; font: 600 14px var(--mono); cursor: pointer; }
  :focus-visible { outline: 2px solid var(--neon); outline-offset: 2px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <svg viewBox="107.0 38.9 560.1 769.3" aria-hidden="true"><path fill="#ccff00" fill-rule="evenodd" d="M530.1 810.1L614.4 764.8L615.4 749.4L387.9 613.9L518.5 538.5L525.1 547.8L525.1 663.3L628.3 614.5L628.3 477.5L666.8 451.5L666.8 265.8L275.6 40.1L260.5 38.5L108.4 131.4L108.4 377.5L244.2 443.4L266.9 443.4L266.9 246.0L280.8 230.9L484.1 348.1L497.2 366.6L128.2 586.0L121.4 606.5L260.8 680.4L287.7 675.8L510.7 803.7Z"/></svg>
    kira.ai
  </div>
  <div class="mode" id="mode">__MODE__</div>
</header>
<div class="quick-bar">
  <button type="button" data-cmd="System status">System status</button>
  <button type="button" data-cmd="List files in current folder">List files</button>
  <button type="button" data-cmd="Consolidate memory">Consolidate memory</button>
</div>
<div id="chat" aria-live="polite">
  <div class="message bot">This page talks to the Kira bridge on this computer. Try "system status" or "list files". No language model is connected; messages are matched against keywords.</div>
</div>
<form id="form">
  <input type="text" id="userInput" placeholder="Type a command" autocomplete="off" aria-label="Message">
  <button type="submit">Send</button>
</form>

<script nonce="__NONCE__">
// The action token arrives in the URL fragment, which is never sent to a server.
let token = new URLSearchParams(location.hash.slice(1)).get("token") || "";
try {
  if (token) sessionStorage.setItem("kiraToken", token);
  else token = sessionStorage.getItem("kiraToken") || "";
} catch (e) {}
if (location.hash) history.replaceState(null, "", location.pathname);

const input = document.getElementById("userInput");
const chat = document.getElementById("chat");

function addDiv(parent, className, text) {
  const d = document.createElement("div");
  d.className = className;
  d.textContent = text;
  parent.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

async function send(msg) {
  addDiv(chat, "message user", msg);
  const bot = addDiv(chat, "message bot", "Working...");
  const headers = { "Content-Type": "application/json" };
  if (token) headers["X-Kira-Token"] = token;
  try {
    const res = await fetch("/api/chat", { method: "POST", headers, body: JSON.stringify({ message: msg }) });
    const data = await res.json();
    bot.textContent = data.reply || data.error || ("Request failed: " + res.status);
    if (data.tool_output) addDiv(bot, "tool-output", data.tool_output);
  } catch (err) {
    bot.textContent = "Error communicating with Kira: " + err;
  }
  chat.scrollTop = chat.scrollHeight;
}

document.getElementById("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const msg = input.value.trim();
  if (!msg) return;
  input.value = "";
  send(msg);
});
document.querySelectorAll("[data-cmd]").forEach((b) => b.addEventListener("click", () => send(b.dataset.cmd)));
</script>
</body>
</html>
"""


class KiraServer(HTTPServer):
    """HTTP server bound to loopback, holding the per-run settings."""

    def __init__(self, port: int = 8080, enable_actions: bool = False, memory_dir: str = "memory"):
        super().__init__((HOST, port), KiraServerHandler)
        self.token = secrets.token_urlsafe(32) if enable_actions else None
        self.evolution = EvolutionEngine(memory_dir=memory_dir)

    def allowed_hosts(self):
        port = self.server_address[1]
        hosts = {f"{name}:{port}" for name in LOCAL_NAMES}
        if port == 80:
            hosts.update(LOCAL_NAMES)
        return hosts


class KiraServerHandler(BaseHTTPRequestHandler):
    timeout = 10  # seconds; a stalled client must not block the server

    def _send(self, status: int, body: bytes, content_type: str, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload):
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _origin_error(self, is_api: bool):
        """Return why the request is not from this machine's own UI, or None."""
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or hosts[0].lower() not in self.server.allowed_hosts():
            return "Host header is not a local address."
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() != "http://" + hosts[0].lower():
            return "Cross-origin requests are not allowed."
        if is_api and self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            return "Cross-origin requests are not allowed."
        return None

    def do_GET(self):
        error = self._origin_error(self.path.startswith("/api/"))
        if error:
            self._send_json(403, {"error": error})
        elif self.path in ("/", "/index.html"):
            nonce = secrets.token_urlsafe(16)
            mode = "actions enabled" if self.server.token else "actions off"
            page = HTML_UI.replace("__NONCE__", nonce).replace("__MODE__", mode)
            csp = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                   "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
                   "frame-ancestors 'none'")
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8",
                       {"Content-Security-Policy": csp})
        elif self.path == "/api/status":
            self._send_json(200, LaptopTools.get_system_status())
        else:
            self._send_json(404, {"error": "Not found."})

    def do_POST(self):
        # Read a size-limited body before any reply, so rejections reach the client
        # instead of turning into a connection reset.
        length_header = self.headers.get("Content-Length", "")
        length = None
        if re.fullmatch(r"[0-9]{1,12}", length_header) and not self.headers.get("Transfer-Encoding"):
            length = int(length_header)
        body = None
        if length is not None and length <= MAX_BODY_BYTES:
            body = self.rfile.read(length)

        error = self._origin_error(True)
        if error:
            return self._send_json(403, {"error": error})
        if self.path != "/api/chat":
            return self._send_json(404, {"error": "Not found."})
        if self.headers.get_content_type() != "application/json":
            return self._send_json(415, {"error": "Content-Type must be application/json."})
        if length is None:
            return self._send_json(411, {"error": "A valid Content-Length is required."})
        if body is None:
            return self._send_json(413, {"error": "Request body is too large."})

        try:
            message = json.loads(body.decode("utf-8"))["message"]
            if not isinstance(message, str):
                raise TypeError("message must be a string")
        except (ValueError, KeyError, TypeError, RecursionError):
            return self._send_json(400, {"error": 'Expected JSON like {"message": "text"}.'})

        self._handle_message(message.strip())

    def _action_refusal(self):
        """Return (status, reply) if a state-changing action must not run, else None."""
        if not self.server.token:
            return 403, "Actions are off. Restart the server with --enable-actions to allow them."
        sent = self.headers.get(TOKEN_HEADER, "")
        if not hmac.compare_digest(sent.encode("utf-8"), self.server.token.encode("utf-8")):
            return 403, "Missing or wrong action token. Open the URL printed when the server started."
        return None

    def _handle_message(self, user_msg: str):
        lower_msg = user_msg.lower()
        tool_output = None
        is_shell = lower_msg.startswith("run:")
        is_status = not is_shell and bool(STATUS_RE.search(lower_msg))
        is_files = not is_shell and not is_status and bool(FILES_RE.search(lower_msg))
        is_memory = not (is_shell or is_status or is_files) and bool(MEMORY_RE.search(lower_msg))

        if is_shell or is_memory:
            refusal = self._action_refusal()
            if refusal:
                status, reply = refusal
                return self._send_json(status, {"reply": reply, "tool_output": None})

        if is_shell:
            cmd = user_msg[4:].strip()
            reply = f"Executed shell command: {cmd}"
            tool_output = LaptopTools.execute_shell(cmd)
        elif is_status:
            reply = "Here is your laptop's current system status:"
            tool_output = json.dumps(LaptopTools.get_system_status(), indent=2)
        elif is_files:
            files = LaptopTools.list_directory(".")
            reply = f"Files in the current directory ({len(files)} items, first 25 shown):"
            tool_output = "\n".join(files[:25])
        elif is_memory:
            reply = "Memory notes written."
            tool_output = self.server.evolution.consolidate_memory()
        else:
            reply = f'Kira received: "{user_msg}". No matching tool, and no model is connected.'

        # Log the exchange locally
        self.server.evolution.log_interaction(
            user_msg, reply + ("\n" + tool_output if tool_output else ""))
        self._send_json(200, {"reply": reply, "tool_output": tool_output})


def start_server(port: int = 8080, enable_actions: bool = False):
    httpd = KiraServer(port, enable_actions)
    url = f"http://{HOST}:{httpd.server_address[1]}/"

    print("=" * 60)
    print("  KIRA LOCAL BRIDGE (this computer only)")
    if httpd.token:
        print("  Actions are ENABLED: 'run:' messages execute in your shell.")
        print("  Open this URL and do not share it:")
        print(f"  {url}#token={httpd.token}")
    else:
        print(f"  URL: {url}")
        print("  Actions are off. Use --enable-actions to allow them.")
    print("=" * 60)
    print("Press Ctrl+C to stop the server.", flush=True)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        httpd.server_close()


def main():
    parser = argparse.ArgumentParser(description="Kira local web bridge (binds 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--enable-actions", action="store_true",
                        help="allow shell commands ('run:') and memory consolidation")
    args = parser.parse_args()
    use_utf8()
    start_server(args.port, args.enable_actions)


if __name__ == "__main__":
    main()
