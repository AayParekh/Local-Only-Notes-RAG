"""web.py - a chat page for your notes on this computer only; the same pipeline and steps as chat.py (spec §5.10).

    uv run python -m journal_rag.app.web --dayone                 # opens http://127.0.0.1:8765 in the browser
    uv run python -m journal_rag.app.web --notes-dir ~/Notes --port 8800 --no-browser

Every question runs the locked pipeline exactly as in the terminal chat (chat.reply): the route step (date rules,
or a schema-forced model for last/first/how-often), the search, the answer and the citation check. The page shows
each answer with its steps, sources and tokens, and the session's cost per question.

Follow-ups: the tab keeps its conversation and sends the last turns with each question (chat.standalone
rewrites the question to stand alone); "New chat" or a new tab starts over. The server keeps none of it.

Feedback: each answer has quick ratings (answer, citations, a reason, a private note). A rating is the only thing
written to disk: the rated answer with its question, steps and trace, appended to <index dir>/feedback.jsonl (owner
only). `python -m journal_rag.app.feedback` summarises it and writes a text-free export for failure analysis.

Privacy: the server listens on 127.0.0.1 only and answers only requests addressed to it (Host and Origin checked,
questions only as JSON), so another web page open in the browser cannot ask it questions. The page loads nothing
from the internet. Unrated answers are not logged; the conversation lives in the browser tab and is gone when it is
closed (the server holds the last answers in memory only, so a rating can be saved).
"""
import argparse
from collections import OrderedDict
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
import uuid
import webbrowser

from journal_rag.app import chat, feedback, mcp_server
from journal_rag.app.mcp_server import AnswerFailed
from journal_rag.config import git_commit

HOST = "127.0.0.1"
PAGE = Path(__file__).with_name("web_page.html")
# KB:DECISION the page's fonts (iA Writer Quattro/Mono, SIL OFL, see fonts/LICENSE.md) are bundled and served from
# here: the page loads nothing from the internet. Only these exact files are served.
FONTS = {p.name: p for p in Path(__file__).with_name("fonts").glob("*.woff2")}
MAX_QUESTION_CHARS = 2000
KEEP_REPLIES = 200   # answers held in memory so they can still be rated; older ones can no longer be
CHAT_ID = re.compile(r"^[0-9a-f]{8,32}$")


class Handler(BaseHTTPRequestHandler):
    notes = router = None
    info = {}
    usages = []
    port = 0
    index_dir = None
    commit = ""
    replies = OrderedDict()   # answer id -> the record a rating saves
    replies_lock = threading.Lock()

    def log_message(self, *args):
        # KB:PRIVACY no request log: the default prints every request line to stderr
        pass

    def _allowed(self):
        # KB:PRIVACY (§2) DNS rebinding and cross-site requests: only Host 127.0.0.1/localhost:<port> is served, and
        # a request from another page (its Origin) is refused. Questions must be JSON, which a plain cross-site form
        # cannot send without a preflight this server never approves.
        names = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host", "") in names and (origin is None or origin in {f"http://{n}" for n in names})

    def _send(self, code, body, ctype="application/json", cache="no-store"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype if ctype.startswith("font/") else f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; font-src 'self'; connect-src 'self'; img-src data:; "
                         "frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj))

    def do_GET(self):
        if not self._allowed():
            return self._json(403, {"error": "forbidden"})
        if self.path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html")
        if self.path.startswith("/fonts/") and self.path[len("/fonts/"):] in FONTS:
            return self._send(200, FONTS[self.path[len("/fonts/"):]].read_bytes(), "font/woff2",
                              cache="max-age=604800")
        if self.path == "/info":
            return self._json(200, {**self.info, "summary": chat.cost_summary(self.usages),
                                    "ratings": {"answer": feedback.ANSWER, "citations": feedback.CITATIONS,
                                                "reason": feedback.REASONS}})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return self._json(403, {"error": "forbidden"})
        if self.path not in ("/ask", "/feedback"):
            return self._json(404, {"error": "not found"})
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._json(415, {"error": "send JSON"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(min(length, 64_000)))
            if not isinstance(body, dict):
                raise TypeError
        except (ValueError, TypeError):
            return self._json(400, {"error": "send a JSON object"})
        if self.path == "/feedback":
            return self._feedback(body)
        try:
            question = str(body["question"]).strip()
            history = body.get("history") if isinstance(body.get("history"), list) else []
            chat_id = str(body.get("chat") or "")
            chat_id = chat_id if CHAT_ID.match(chat_id) else ""
            turn = max(0, int(body.get("turn", len(history))))   # the page sends only the last turns as history
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._json(400, {"error": "send {\"question\": \"...\"}"})
        if not question:
            return self._json(400, {"error": "empty question"})
        # KB:DECISION the reply streams as JSON lines ({"step": ...} as each happens, then {"done": reply}), so the
        # page shows the route and search while the answer model is still writing.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()
        try:
            r = chat.reply(self.notes, question[:MAX_QUESTION_CHARS], self.router, on_step=lambda s: emit({"step": s}),
                           history=history)
        except (AnswerFailed, mcp_server.ToolError) as e:
            return emit({"done": {"error": str(e)}})
        except BrokenPipeError:   # the tab was closed mid-answer
            return
        self.usages.append(r["usage"])
        rid = uuid.uuid4().hex
        self._remember(rid, {
            "id": rid, "chat": chat_id, "turn": turn, "asked": question[:MAX_QUESTION_CHARS],
            **{k: r[k] for k in ("question", "answer", "sources", "passages", "flags", "steps", "trace", "usage")},
            "model": self.notes.cfg["llm_model"], "router": self.router,
            "prompt_version": self.notes.cfg.get("prompt_version", ""), "commit": self.commit})
        emit({"done": {**r, "id": rid, "usage_line": chat.usage_line(r["usage"]),
                       "summary": chat.cost_summary(self.usages)}})

    def _remember(self, rid, record):
        with self.replies_lock:
            self.replies[rid] = record
            while len(self.replies) > KEEP_REPLIES:
                self.replies.popitem(last=False)

    def _feedback(self, body):
        try:
            rating = feedback.clean_rating(body)
        except (ValueError, AttributeError) as e:
            return self._json(400, {"error": str(e)})
        with self.replies_lock:
            record = self.replies.get(str(body.get("id", "")))
            if record is None:
                return self._json(404, {"error": "this answer is no longer on the server (restarted?); not saved"})
            # KB:PRIVACY (§2) the record holds question and answer text: it goes only to the owner-only file
            # beside the index (feedback.append), never to stderr; feedback.py exports it without text.
            feedback.append(self.index_dir, {**record, "saved_at": datetime.now().isoformat(timespec="seconds"),
                                             "rating": rating})
        self._json(200, {"saved": True})

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    chat.add_source_args(ap)
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page in the browser")
    args = ap.parse_args()
    notes, router, stats = chat.open_notes(ap, args)
    Handler.notes, Handler.router, Handler.port = notes, router, args.port
    Handler.index_dir, Handler.commit = notes.vault.index_dir, git_commit()   # the code this server runs
    Handler.info = {"notes": stats["notes"], "model": notes.cfg["llm_model"], "router": router,
                    "prompt": notes.cfg["prompt_version"],
                    "today": f"{date.today():%A, %Y-%m-%d}", "stale": stats.get("stale", "")}
    server = ThreadingHTTPServer((HOST, args.port), Handler)
    url = f"http://{HOST}:{args.port}/"
    print(f"Open {url} (this computer only). Ctrl-C to stop.", file=sys.stderr)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if Handler.usages:
            print("\n" + chat.cost_summary(Handler.usages), file=sys.stderr)


if __name__ == "__main__":
    main()
