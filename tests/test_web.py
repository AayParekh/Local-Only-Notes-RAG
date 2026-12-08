"""web.py: the page, the /ask endpoint, and the localhost-only checks (fake answer model, example notes)."""
import http.client
from http.server import ThreadingHTTPServer
import json
import threading

import pytest
from test_chat import notes, router, vault_dir  # noqa: F401  (fixtures)

from journal_rag.app import feedback, web


@pytest.fixture
def server(notes, router):  # noqa: F811
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    port = httpd.server_address[1]
    web.Handler.notes, web.Handler.router, web.Handler.port = notes, "m", port
    web.Handler.info, web.Handler.usages = {"notes": 11, "model": "fake", "today": "x", "stale": ""}, []
    web.Handler.index_dir, web.Handler.commit = notes.vault.index_dir, "abc123"
    web.Handler.replies.clear()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield port
    httpd.shutdown()
    httpd.server_close()


def request(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.getheader("Content-Type", ""), data


def ask(port, question, history=None, **headers):
    h = {"Content-Type": "application/json", **headers}
    body = {"question": question, **({"history": history} if history is not None else {})}
    return request(port, "POST", "/ask", json.dumps(body), h)


def test_page_and_info(server):
    status, ctype, body = request(server, "GET", "/")
    assert status == 200 and ctype.startswith("text/html") and b"<title>Notes</title>" in body
    assert b".innerHTML" not in body and b"insertAdjacentHTML" not in body   # note text only ever set as text
    status, _, body = request(server, "GET", "/info")
    assert status == 200 and json.loads(body)["notes"] == 11


def test_bundled_fonts_only(server):
    status, ctype, body = request(server, "GET", "/fonts/iAWriterQuattroS-Regular.woff2")
    assert status == 200 and ctype == "font/woff2" and body[:4] == b"wOF2"
    assert request(server, "GET", "/fonts/LICENSE.md")[0] == 404             # only the .woff2 files
    assert request(server, "GET", "/fonts/../web.py")[0] == 404


def test_ask_runs_the_pipeline(server, notes):  # noqa: F811
    status, ctype, body = ask(server, "What did I do on April 2?")
    lines = [json.loads(x) for x in body.decode().splitlines()]
    assert status == 200 and ctype.startswith("application/x-ndjson")
    assert [x["step"] for x in lines[:-1]] == lines[-1]["done"]["steps"]   # each step streamed before the answer
    r = lines[-1]["done"]
    assert r["answer"] == "100 kg for 3 [1]"
    assert r["steps"][0] == 'route: date rule: "april 2" -> 2026-04-02'
    assert r["steps"][1].startswith("search: notes dated 2026-04-02")
    assert notes.seen[-1] == ["Daily/2026-04-02.md"] and r["summary"].startswith("1 question")
    assert r["passages"] == [{"n": 1, "title": r["passages"][0]["title"], "cited": True, "text": "p1"}]


def test_refuses_other_hosts_origins_and_non_json(server):
    assert request(server, "GET", "/", headers={"Host": "evil.example:80"})[0] == 403   # DNS rebinding
    assert ask(server, "x", Origin="http://evil.example")[0] == 403                    # another page
    assert ask(server, "x", Origin=f"http://localhost:{server}")[0] == 200
    status, _, _ = request(server, "POST", "/ask", "question=x", {"Content-Type": "text/plain"})
    assert status == 415                                                                # a plain form post
    assert ask(server, "   ")[0] == 400


def test_follow_up_through_the_page(server, router):  # noqa: F811
    router["rewrite"] = "What did I do on April 2?"
    _, _, body = ask(server, "and that day?", history=[{"q": "When did I squat?", "a": "On 2026-04-02 [1]."}])
    done = json.loads(body.decode().splitlines()[-1])["done"]
    assert done["steps"][0] == 'follow-up: rewritten as "What did I do on April 2?"'
    assert done["question"] == "What did I do on April 2?"


def rate(port, **body):
    status, _, data = request(port, "POST", "/feedback", json.dumps(body), {"Content-Type": "application/json"})
    return status, json.loads(data)


def test_ratings_are_saved_privately_and_exported_without_text(server, notes):  # noqa: F811
    status, _, body = request(server, "GET", "/info")
    assert set(json.loads(body)["ratings"]) == {"answer", "citations", "reason"}
    _, _, body = ask(server, "What did I do on April 2?", **{})
    done = json.loads(body.decode().splitlines()[-1])["done"]
    assert done["trace"]["route"] == "day" and done["trace"]["passages"] >= 1
    assert done["trace"]["label"] == "fact"   # the answer prompt's router label

    assert rate(server, id=done["id"], answer="partial")[0] == 200
    assert rate(server, id=done["id"], answer="partial", citations="wrong", reason="wrong_note",
                note="private words")[0] == 200
    assert rate(server, id=done["id"], answer="meh")[0] == 400          # not in the vocabulary
    assert rate(server, id="0" * 32, answer="good")[0] == 404          # unknown answer: nothing written

    index_dir = notes.vault.index_dir
    path = index_dir / feedback.FILE
    assert path.stat().st_mode & 0o777 == 0o600 and len(path.read_text().splitlines()) == 2
    (r,) = feedback.latest(index_dir).values()                          # the latest line wins
    assert r["rating"] == {"answer": "partial", "citations": "wrong", "reason": "wrong_note", "note": "private words"}
    assert r["answer"] == "100 kg for 3 [1]" and r["commit"] == "abc123"

    exported = json.dumps(feedback.redact(r))
    for text in ["April", "100 kg", "private words", *r["sources"], *r["steps"]]:
        assert text not in exported                                     # KB:PRIVACY no text in the export
    assert '"reason": "wrong_note"' in exported and '"has_note": true' in exported
    assert "partial" in feedback.summary([r]) and "wrong_note" not in feedback.summary([r])
