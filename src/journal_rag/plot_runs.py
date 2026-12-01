"""plot_runs.py - every run in eval/results.csv as a scatter of score against run number, grouped by §7 stage.

    uv run python -m journal_rag.plot_runs                  # dev split, writes eval/runs.html and opens it
    uv run python -m journal_rag.plot_runs --split holdout
    uv run python -m journal_rag.plot_runs --no-open

One point per row, in the order the rows were logged. Buttons switch the score: recall@5 (the default), context
recall within the token budget, context recall at k_final, and the judge's accuracy (answer runs only). Shaded bands
are stages (STAGES below); dashed lines mark a change of question file, and scores on either side of one are not
comparable (a different question set, or fixed references). Hover a point for its settings; a table sits below.

Prints nothing but the output path; the page holds settings and scores only (no note text).
"""
import argparse
import json
from pathlib import Path
import webbrowser

import pandas as pd

from journal_rag.config import RESULTS_PATH

OUT_PATH = RESULTS_PATH.parent / "runs.html"
# KB:GOTCHA results.csv has no stage column, so stages are the timestamp of each one's first run (from context.md §7).
# A run belongs to the last stage that started at or before it. Starting a new stage = add a line here.
STAGES = [("2026-10-17T00:00:00", "Oct, old question set"),
          ("2026-11-26T20:12:00", "Stage 0"),
          ("2026-11-26T20:31:00", "Stage 1: index"),
          ("2026-11-26T21:32:00", "Stage 2: search"),
          ("2026-11-26T21:46:00", "Stage 3: reranker"),
          ("2026-11-26T22:10:00", "Judge check"),
          ("2026-11-27T16:48:00", "Stage 4: answer model"),
          ("2026-11-28T12:00:00", "Stage 5: prompt")]
METRICS = [("recall5", "recall@5"), ("context_budget_all", "context recall, budget"),
           ("context_all", "context recall, k_final"), ("judge_acc", "judge accuracy")]
SHOWN_KEYS = ["embed_model", "chunk_tokens", "search_method", "rerank_on", "k_candidates", "k_final", "llm_model",
              "prompt_version"]


def stage_of(ts):
    label = STAGES[0][1]
    for start, name in STAGES:
        if ts >= start:
            label = name
    return label


def load_runs(split):
    df = pd.read_csv(RESULTS_PATH, dtype=str).fillna("")
    df = df[df["split"] == split].reset_index(drop=True)
    runs = []
    for i, r in df.iterrows():
        scores = {m: float(r[m]) if r.get(m, "") != "" else None for m, _ in METRICS}
        settings = {k: r[k].split("/")[-1] for k in SHOWN_KEYS if r.get(k, "")}
        runs.append(dict(n=i + 1, ts=r["timestamp"], run_id=r["run_id"], qfile=r["questions_sha"][:8],
                         stage=stage_of(r["timestamp"]), scores=scores, settings=settings))
    return runs


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>journal-rag runs</title>
<style>
.viz-root { color-scheme: light; --page:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7;
  --axis:#c2c2c2; --band:#f3f3f3; --series:#257de0; --ring:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --page:#0b0b0b; --surface:#191919;
  --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --band:#222222; --series:#338ced;
  --ring:rgba(255,255,255,0.10); } }
body { margin:0; }
.viz-root { background:var(--page); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
  min-height:100vh; padding:28px; box-sizing:border-box; }
.card { background:var(--surface); border:1px solid var(--ring); border-radius:12px; padding:20px 24px;
  max-width:1200px; margin:0 auto; }
h1 { font-size:18px; margin:0 0 4px; font-weight:600; }
.sub { color:var(--ink2); margin:0 0 16px; max-width:80ch; }
.controls { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px; }
.controls button { font:inherit; font-size:13px; padding:5px 12px; border-radius:999px; cursor:pointer;
  border:1px solid var(--ring); background:transparent; color:var(--ink2); }
.controls button[aria-pressed="true"] { background:var(--ink); color:var(--surface); border-color:var(--ink); }
.old { display:block; color:var(--ink2); font-size:13px; margin-bottom:8px; }
svg { display:block; width:100%; height:auto; overflow:visible; }
svg text { fill:var(--ink2); font-size:11px; font-variant-numeric:tabular-nums; }
.tip { position:fixed; pointer-events:none; background:var(--surface); color:var(--ink); border:1px solid var(--ring);
  border-radius:8px; padding:8px 10px; font-size:12px; box-shadow:0 4px 16px rgba(0,0,0,.12); display:none;
  max-width:300px; }
.tip b { font-size:14px; } .tip .k { color:var(--ink2); }
details { margin-top:16px; } summary { cursor:pointer; color:var(--ink2); }
table { border-collapse:collapse; font-size:12px; margin-top:8px; font-variant-numeric:tabular-nums; width:100%; }
th, td { text-align:left; padding:3px 8px; border-bottom:1px solid var(--grid); white-space:nowrap; }
th { color:var(--ink2); font-weight:500; }
</style></head>
<body><div class="viz-root"><div class="card">
<h1 id="title"></h1>
<p class="sub">One point per run, in logged order (__SPLIT__ split). Shaded bands are stages; dashed lines mark a new
question file, and scores on either side of one are not comparable. Hover a point for its settings.</p>
<div class="controls" id="controls"></div>
<label class="old"><input type="checkbox" id="old"> show the October runs (old question set)</label>
<svg id="chart" viewBox="0 0 1150 440" role="img" aria-labelledby="title"></svg>
<details><summary>Table</summary><table id="table"></table></details>
</div><div class="tip" id="tip"></div></div>
<script>
const ALL = __RUNS__, METRICS = __METRICS__, OLD = __OLD__;
let RUNS = ALL.filter(r => r.stage !== OLD);
const W = 1150, H = 440, M = {l:48, r:12, t:44, b:28};
const svg = document.getElementById("chart"), tip = document.getElementById("tip");
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); (parent || svg).appendChild(e); return e; };
const pct = v => (v * 100).toFixed(1) + "%";
let metric = METRICS[0][0];

function draw() {
  svg.replaceChildren();
  const label = METRICS.find(m => m[0] === metric)[1];
  document.getElementById("title").textContent = label + " by run";
  const pts = RUNS.filter(r => r.scores[metric] !== null);
  const vals = pts.map(r => r.scores[metric]);
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.02) * 10) / 10), hi = 1;
  // x is by place on screen (i), not run number (n): hiding the October runs leaves no gap
  const step = (W - M.l - M.r) / RUNS.length, xi = i => M.l + (i + 0.5) * step;
  const y = v => M.t + (hi - v) / (hi - lo) * (H - M.t - M.b);
  // stage bands, alternating, labelled above the plot (labels kept inside the plot's width)
  const stages = [];
  RUNS.forEach((r, i) => { const s = stages.at(-1);
    if (s && s.name === r.stage) s.last = i; else stages.push({name: r.stage, first: i, last: i}); });
  stages.forEach((s, k) => {
    const x0 = M.l + s.first * step, x1 = M.l + (s.last + 1) * step;
    if (k % 2 === 0) el("rect", {x: x0, y: M.t, width: x1 - x0, height: H - M.t - M.b, fill: "var(--band)"});
    const t = el("text", {x: (x0 + x1) / 2, y: k % 2 ? M.t - 8 : M.t - 22, "text-anchor": "middle"});
    t.textContent = s.name;
    const w = t.getComputedTextLength(), mid = Math.min(Math.max((x0 + x1) / 2, M.l + w / 2), W - M.r - w / 2);
    t.setAttribute("x", mid);
  });
  for (let v = lo; v <= hi + 1e-9; v += 0.1) {
    el("line", {x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: "var(--grid)", "stroke-width": 1});
    const t = el("text", {x: M.l - 8, y: y(v) + 4, "text-anchor": "end"}); t.textContent = Math.round(v * 100) + "%";
  }
  el("line", {x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, stroke: "var(--axis)", "stroke-width": 1});
  RUNS.forEach((r, i) => {
    r.i = i;
    if (i && r.qfile !== RUNS[i - 1].qfile)
      el("line", {x1: M.l + i * step, x2: M.l + i * step, y1: M.t, y2: H - M.b, stroke: "var(--ink2)",
                  "stroke-width": 1, "stroke-dasharray": "4 4"});
    if (i === 0 || r.n % 10 === 0) {
      const t = el("text", {x: xi(i), y: H - M.b + 16, "text-anchor": "middle"}); t.textContent = r.n; }
  });
  const xl = el("text", {x: W - M.r, y: H - 2, "text-anchor": "end"}); xl.textContent = "run #";
  pts.forEach(r => {
    const cx = xi(r.i), cy = y(r.scores[metric]);
    el("circle", {cx, cy, r: 4.5, fill: "var(--series)", stroke: "var(--surface)", "stroke-width": 2});
    const hit = el("circle", {cx, cy, r: 10, fill: "transparent", style: "cursor:default"});
    hit.addEventListener("mousemove", e => {
      tip.innerHTML = `<b>${pct(r.scores[metric])}</b> ${label}<br><span class="k">run ${r.n} · ${r.stage}</span><br>`
        + `<span class="k">${r.run_id || r.ts} · questions ${r.qfile}</span><br>`
        + Object.entries(r.settings).map(([k, v]) => `<span class="k">${k}</span> ${v}`).join("<br>");
      tip.style.display = "block";
      tip.style.left = Math.min(e.clientX + 14, innerWidth - 320) + "px"; tip.style.top = (e.clientY + 14) + "px";
    });
    hit.addEventListener("mouseleave", () => tip.style.display = "none");
  });
}

const controls = document.getElementById("controls");
METRICS.forEach(([key, label]) => {
  const b = document.createElement("button"); b.textContent = label;
  b.onclick = () => { metric = key; [...controls.children].forEach(c => c.setAttribute("aria-pressed", c === b)); draw(); };
  b.setAttribute("aria-pressed", key === metric); controls.appendChild(b);
});
document.getElementById("old").onchange = e => {
  RUNS = e.target.checked ? ALL : ALL.filter(r => r.stage !== OLD); draw(); };
const table = document.getElementById("table");
table.innerHTML = "<tr><th>#</th><th>stage</th><th>run</th><th>questions</th>"
  + METRICS.map(m => `<th>${m[1]}</th>`).join("") + "<th>settings</th></tr>"
  + ALL.map(r => `<tr><td>${r.n}</td><td>${r.stage}</td><td>${r.run_id || r.ts}</td><td>${r.qfile}</td>`
    + METRICS.map(m => `<td>${r.scores[m[0]] === null ? "" : pct(r.scores[m[0]])}</td>`).join("")
    + `<td>${Object.values(r.settings).join(" · ")}</td></tr>`).join("");
draw();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    runs = load_runs(args.split)
    html = (PAGE.replace("__RUNS__", json.dumps(runs)).replace("__METRICS__", json.dumps(METRICS))
            .replace("__OLD__", json.dumps(STAGES[0][1])).replace("__SPLIT__", args.split))
    args.out.write_text(html)
    print(f"{len(runs)} runs -> {args.out}")
    if not args.no_open:
        webbrowser.open(args.out.resolve().as_uri())


if __name__ == "__main__":
    main()
