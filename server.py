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
import base64
import secrets
import argparse
from pathlib import Path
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

# The page shows which keyword matched while a reply is pending. It reads the
# same patterns the handler uses, in the same order.
ROUTES = json.dumps([
    {"pattern": STATUS_RE.pattern, "tool": "system status"},
    {"pattern": FILES_RE.pattern, "tool": "file list"},
    {"pattern": MEMORY_RE.pattern, "tool": "memory notes"},
])

FONT_DIR = Path(__file__).resolve().parent / "docs" / "fonts"


def _font_css() -> str:
    """Inline the site's mono font so the page loads nothing from elsewhere."""
    rules = []
    for weight in (400, 600):
        path = FONT_DIR / f"ibm-plex-mono-latin-{weight}-normal.woff2"
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            rules.append(f'@font-face {{ font-family: "Kira Mono"; font-weight: {weight}; font-display: swap; '
                         f'src: url(data:font/woff2;base64,{data}) format("woff2"); }}')
    return "\n".join(rules)


FONT_CSS = _font_css()


MARK = (
    '<path fill="#ccff00" fill-rule="evenodd" d="M530.1 810.1L614.4 764.8L615.4 749.4L387.9 613.9L518.5 5'
    '38.5L525.1 547.8L525.1 663.3L628.3 614.5L628.3 477.5L666.8 451.5L666.8 265.8L275.6 40.1L260.5 38.5L1'
    '08.4 131.4L108.4 377.5L244.2 443.4L266.9 443.4L266.9 246.0L280.8 230.9L484.1 348.1L497.2 366.6L128.2'
    ' 586.0L121.4 606.5L260.8 680.4L287.7 675.8L510.7 803.7Z"/>'
)

HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kira local bridge</title>
<link rel="icon" href="data:,">
<style nonce="__NONCE__">
__FONTS__
  :root {
    --neon: #ccff00;
    --bg: #000;
    --panel: #0c0d09;
    --line: #25281a;
    --edge: #5c6148;
    --text: #ecefe2;
    --dim: #9a9e8c;
    --wide: "Archivo", "Segoe UI", system-ui, sans-serif;
    --mono: "Kira Mono", ui-monospace, Consolas, monospace;
    color-scheme: dark;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font: 400 15px/1.55 var(--wide); display: flex; flex-direction: column; height: 100vh; height: 100dvh; overflow: hidden; }
  header, .tools, main, form { width: 100%; max-width: 900px; margin: 0 auto; padding-left: 16px; padding-right: 16px; }
  header { padding-top: 14px; padding-bottom: 14px; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  h1 { display: flex; align-items: center; gap: 10px; font-size: 21px; font-weight: 800; }
  h1 svg { width: 24px; height: 33px; }
  .mode { font: 600 12px/1.3 var(--mono); border: 1px solid var(--neon); color: var(--neon); padding: 7px 10px; }
  .mode.off { border-color: var(--edge); color: var(--dim); }
  .tools { padding-bottom: 12px; }
  .quick { display: flex; flex-wrap: wrap; gap: 8px; }
  button { font: 600 13px/1.3 var(--mono); min-height: 44px; padding: 8px 14px; background: var(--panel); border: 1px solid var(--edge); color: var(--text); cursor: pointer; }
  button:hover:not(:disabled) { color: var(--neon); border-color: var(--neon); }
  button:disabled { color: var(--dim); border-style: dashed; cursor: not-allowed; }
  .hint { margin-top: 8px; color: var(--dim); font: 400 12px/1.6 var(--mono); }
  code { font-family: var(--mono); color: var(--text); }
  main { flex: 1; min-height: 0; display: flex; }
  #chat { flex: 1; min-width: 0; overflow-y: auto; overflow-x: hidden; padding: 16px 0; border-top: 1px solid var(--line); display: flex; flex-direction: column; gap: 12px; }
  #chat > * { flex: 0 0 auto; }
  .message { max-width: min(88%, 720px); padding: 11px 14px; overflow-wrap: anywhere; white-space: pre-wrap; }
  .user { align-self: flex-end; background: var(--neon); color: #000; font: 600 14px/1.55 var(--mono); }
  .bot { align-self: flex-start; background: var(--panel); border: 1px solid var(--line); }
  .bot.wide { width: min(100%, 720px); max-width: 100%; }
  .bot.problem { border-color: var(--neon); border-style: dashed; }
  .route { display: flex; flex-wrap: wrap; align-items: center; margin-bottom: 8px; font: 400 12px/1.4 var(--mono); color: var(--dim); }
  .route span { border: 1px solid var(--edge); padding: 4px 8px; background: var(--bg); }
  .route span + span { margin-left: -1px; border-color: var(--neon); color: var(--neon); }
  .tool-output { margin-top: 10px; border: 1px solid var(--line); background: var(--bg); }
  .tool-output pre { font: 400 13px/1.6 var(--mono); padding: 10px 12px; white-space: pre-wrap; overflow-wrap: anywhere; overflow: hidden; }
  .tool-output.folded pre { max-height: calc(8 * 1.6em + 10px); }
  .tool-output button { width: 100%; border: 0; border-top: 1px solid var(--line); color: var(--neon); }
  .retry { margin-top: 10px; display: block; }
  form { border-top: 1px solid var(--line); padding-top: 12px; padding-bottom: max(12px, env(safe-area-inset-bottom)); display: flex; gap: 8px; }
  input { flex: 1; min-width: 0; min-height: 46px; background: var(--panel); border: 1px solid var(--edge); color: var(--text); padding: 10px 14px; font: 400 16px var(--mono); }
  input::placeholder { color: var(--dim); }
  form button { background: var(--neon); color: #000; border-color: var(--neon); padding: 8px 20px; }
  form button:hover:not(:disabled) { color: #000; background: var(--text); border-color: var(--text); }
  :focus-visible { outline: 2px solid var(--neon); outline-offset: 2px; }
  noscript p { padding: 12px 16px; border-top: 1px solid var(--line); }
  @media (prefers-reduced-motion: no-preference) {
    .message { animation: enter .28s cubic-bezier(.2,.8,.2,1) both; transform-origin: left bottom; }
    .user { transform-origin: right bottom; }
    .route span:first-child { animation: join-left .42s cubic-bezier(.2,.8,.2,1) both; }
    .route span + span { animation: join-right .42s cubic-bezier(.2,.8,.2,1) both; }
    .waiting .route span + span { animation: join-right .42s cubic-bezier(.2,.8,.2,1) both, wait .9s ease-in-out .42s infinite alternate; }
    .mode.refused { animation: shake .36s ease; }
    button { transition: color .15s, border-color .15s, background-color .15s; }
  }
  @keyframes enter { from { opacity: 0; transform: translateY(10px) scale(.96); } }
  @keyframes join-left { from { opacity: 0; transform: translateX(-14px); } }
  @keyframes join-right { from { opacity: 0; transform: translateX(22px); } }
  @keyframes wait { to { opacity: .45; } }
  @keyframes shake { 25% { transform: translateX(-6px); } 50% { transform: translateX(5px); } 75% { transform: translateX(-3px); } }
</style>
</head>
<body>
<header>
  <h1>
    <svg viewBox="107.0 38.9 560.1 769.3" aria-hidden="true">__MARK__</svg>
    kira.ai
  </h1>
  <div class="mode" id="mode">__MODE__</div>
</header>
<div class="tools">
  <div class="quick">
    <button type="button" data-cmd="System status">System status</button>
    <button type="button" data-cmd="List files in current folder">List files</button>
    <button type="button" data-cmd="Consolidate memory" id="memory">Consolidate memory</button>
  </div>
  <p class="hint" id="hint"></p>
</div>
<main>
  <div id="chat" role="log" aria-label="Conversation" tabindex="0">
    <div class="message bot">This page talks to the Kira bridge on this computer. Try "system status" or "list files". No language model is connected; messages are matched against keywords.</div>
  </div>
</main>
<noscript><p>This page needs JavaScript to send messages.</p></noscript>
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

const ROUTES = __ROUTES__;
const input = document.getElementById("userInput");
const chat = document.getElementById("chat");
const mode = document.getElementById("mode");
const hint = document.getElementById("hint");
const calm = matchMedia("(prefers-reduced-motion: reduce)");

function add(parent, tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  parent.appendChild(node);
  return node;
}

function scrollDown() { chat.scrollTop = chat.scrollHeight; }

function describeMode() {
  const enabled = mode.textContent.trim() === "actions enabled";
  const usable = enabled && !!token;
  mode.classList.toggle("off", !usable);
  document.getElementById("memory").disabled = !usable;
  hint.textContent = "";
  if (usable) {
    hint.append("Start a message with ");
    add(hint, "code", "", "run:");
    hint.append(" to execute it in your shell, for example ");
    add(hint, "code", "", "run: python --version");
    hint.append(".");
  } else if (enabled) {
    hint.textContent = "Actions need the token. Open the URL printed when the server started.";
  } else {
    hint.append("Shell commands and memory notes are off. To allow them, restart with ");
    add(hint, "code", "", "--enable-actions");
    hint.append(".");
  }
}

function route(msg) {
  const lower = msg.toLowerCase();
  if (lower.startsWith("run:")) return ["run:", "shell"];
  for (const r of ROUTES) {
    const found = lower.match(new RegExp(r.pattern));
    if (found) return [found[0], r.tool];
  }
  return null;
}

function showOutput(bot, text) {
  const box = add(bot, "div", "tool-output");
  const pre = add(box, "pre", "", text);
  const lines = text.split("\n").length;
  bot.classList.add("wide");
  if (lines <= 10 && text.length <= 700) return;
  box.classList.add("folded");
  const label = lines > 1 ? "Show all " + lines + " lines" : "Show all of it";
  const more = add(box, "button", "", label);
  more.type = "button";
  more.setAttribute("aria-expanded", "false");
  more.addEventListener("click", () => {
    const from = pre.offsetHeight;
    const open = !box.classList.toggle("folded");
    more.textContent = open ? "Show less" : label;
    more.setAttribute("aria-expanded", String(open));
    const to = pre.offsetHeight;
    if (!calm.matches) {
      pre.animate([{ height: from + "px", maxHeight: "none" }, { height: to + "px", maxHeight: "none" }],
                  { duration: 260, easing: "ease" });
    }
  });
}

async function send(msg, again) {
  if (!again) add(chat, "div", "message user", msg);
  const bot = add(chat, "div", "message bot waiting");
  bot.setAttribute("aria-busy", "true");
  const match = route(msg);
  const chips = add(bot, "div", "route");
  add(chips, "span", "", match ? match[0] : "no keyword");
  add(chips, "span", "", match ? match[1] : "plain reply");
  const reply = add(bot, "div", "", "Working...");
  scrollDown();
  const headers = { "Content-Type": "application/json" };
  if (token) headers["X-Kira-Token"] = token;
  try {
    const res = await fetch("/api/chat", { method: "POST", headers, body: JSON.stringify({ message: msg }) });
    const data = await res.json();
    reply.textContent = data.reply || data.error || ("Request failed: " + res.status);
    if (data.tool_output) showOutput(bot, data.tool_output);
    if (!res.ok) bot.classList.add("problem");
    if (res.status === 403) {
      mode.classList.remove("refused");
      void mode.offsetWidth;
      mode.classList.add("refused");
    }
  } catch (err) {
    bot.classList.add("problem");
    reply.textContent = "Could not reach the bridge. Check that server.py is still running.";
    const retry = add(bot, "button", "retry", "Try again");
    retry.type = "button";
    retry.addEventListener("click", () => { bot.remove(); send(msg, true); });
  }
  bot.classList.remove("waiting");
  bot.removeAttribute("aria-busy");
  scrollDown();
}

document.getElementById("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const msg = input.value.trim();
  if (!msg) { input.focus(); return; }
  input.value = "";
  send(msg);
});
document.querySelectorAll("[data-cmd]").forEach((b) => b.addEventListener("click", () => send(b.dataset.cmd)));
describeMode();
</script>
</body>
</html>
""".replace("__MARK__", MARK).replace("__FONTS__", FONT_CSS).replace("__ROUTES__", ROUTES)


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
                   "connect-src 'self'; img-src data:; font-src data:; base-uri 'none'; form-action 'none'; "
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
            shown = ", first 25 shown" if len(files) > 25 else ""
            reply = f"Files in the current directory ({len(files)} items{shown}):"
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
