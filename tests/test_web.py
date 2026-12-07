"""web.py: the page, the /ask endpoint, and the localhost-only checks (fake answer model, example notes)."""
import http.client
from http.server import ThreadingHTTPServer
import json
import threading

import pytest
from test_chat import notes, router, vault_dir  # noqa: F401  (fixtures)

from journal_rag import web


@pytest.fixture
def server(notes, router):  # noqa: F811
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    port = httpd.server_address[1]
    web.Handler.notes, web.Handler.router, web.Handler.port = notes, "m", port
    web.Handler.info, web.Handler.usages = {"notes": 11, "model": "fake", "today": "x", "stale": ""}, []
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
