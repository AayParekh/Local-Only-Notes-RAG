"""plot_runs.py - every run in eval/results.csv as a scatter of score against run number, grouped by §7 stage.

    uv run python -m journal_rag.evals.plot_runs                  # dev split: eval/plots/runs.html (opened) and one PNG per score
    uv run python -m journal_rag.evals.plot_runs --split holdout
    uv run python -m journal_rag.evals.plot_runs --old            # include the October runs (old question set)
    uv run python -m journal_rag.evals.plot_runs --no-open

One point per row, in the order the rows were logged. Scores: recall@5, context recall within the token budget, context
recall at k_final, and the judge's accuracy (answer runs only); the page switches between them with buttons and each
gets its own transparent PNG (eval/plots/runs_<score>.png). Shaded bands are stages (STAGES below); dashed lines mark a change of
question file, and scores on either side of one are not comparable (a different question set, or fixed references).
Each chart starts at the first stage with that score. Each stage's winners (WINNERS below) are blue and labelled;
every other run is gray. On the page, hover a point for its settings; a table sits below. The October runs are hidden
unless --old (on the page, a checkbox).

Prints nothing but the output paths; the outputs hold settings and scores only (no note text).
"""
import argparse
import json
from pathlib import Path
import webbrowser

import pandas as pd

from journal_rag.config import RESULTS_PATH

OUT_DIR = RESULTS_PATH.parent / "plots"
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
# KB:DECISION a stage's winners are the runs with the settings its decision locked (context.md §7), by run_id; a
# stage that carried both chunk sizes on has two. Stage 0 decided nothing, so it has none. Deciding a stage = add its winning run(s) here.
WINNERS = {"20261126T203109": "bge-small 150", "20261126T204838": "bge-small 250",
           "20261126T213213": "dense 150", "20261126T213259": "dense 250",
           "20261126T214711": "no rerank 150", "20261126T214913": "no rerank 250",
           "20261127T174048": "e4b 150:10",
           "20261207T173952": "e4b v14", "20261207T191630": "e4b v14"}  # stage 5: v14 (dev, holdout), adopted 2026-12-07
METRICS = [("recall5", "recall@5"), ("context_budget_all", "context recall, budget"),
           ("context_all", "context recall, k_final"), ("judge_acc", "judge accuracy")]
SHOWN_KEYS = ["embed_model", "chunk_tokens", "search_method", "rerank_on", "k_candidates", "k_final", "llm_model",
              "prompt_version"]
# KB:DECISION PNGs are transparent, so every color must read on white and on a dark page alike: mid-gray inks
# (>= 3:1 on both), translucent bands and grid, no white rings or label boxes. The page has its own light/dark colors.
INK, INK2, WINNER, OTHER = "#7a7a7a", "#8c8c8c", "#3a86e0", "#8c8c8c"
GRID, AXIS, BAND = (0.5, 0.5, 0.5, 0.22), (0.5, 0.5, 0.5, 0.55), (0.5, 0.5, 0.5, 0.10)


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
                         stage=stage_of(r["timestamp"]), winner=WINNERS.get(r["run_id"], ""), scores=scores,
                         settings=settings))
    return runs


def y_floor(vals):
    """Bottom of the y axis: the 10% step at least 2 points below the lowest score."""
    return max(0.0, int((min(vals) - 0.02) * 10) / 10)


def write_pngs(runs, out_dir, split):
    import matplotlib  # lazy: only the PNGs need it
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.transforms import blended_transform_factory

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    paths = []
    for key, label in METRICS:
        scored = [r for r in runs if r["scores"][key] is not None]
        if not scored:
            continue
        runs_k = runs[[r["stage"] for r in runs].index(scored[0]["stage"]):]  # from the first stage with a score
        pts = [(i, r) for i, r in enumerate(runs_k) if r["scores"][key] is not None]
        stages = []
        for i, r in enumerate(runs_k):
            if stages and stages[-1]["name"] == r["stage"]:
                stages[-1]["last"] = i
            else:
                stages.append(dict(name=r["stage"], first=i, last=i))
        fig, ax = plt.subplots(figsize=(12, 4.8), dpi=160)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.17)
        top = blended_transform_factory(ax.transData, ax.transAxes)
        for k, s in enumerate(stages):
            x0, x1 = s["first"] - 0.5, s["last"] + 0.5
            if k % 2 == 0:
                ax.axvspan(x0, x1, color=BAND, lw=0, zorder=0)
            # first and last labels hug their band's outer edge so they stay inside the figure
            x, ha = ((x0, "left") if k == 0 else (x1, "right") if k == len(stages) - 1 else ((x0 + x1) / 2, "center"))
            ax.text(x, 1.10 if k % 2 == 0 else 1.03, s["name"], transform=top, ha=ha, va="bottom", color=INK2)
        for i in range(1, len(runs_k)):
            if runs_k[i]["qfile"] != runs_k[i - 1]["qfile"]:
                ax.axvline(i - 0.5, color=INK2, lw=0.8, ls=(0, (4, 4)), zorder=1)
        others = [(i, r["scores"][key]) for i, r in pts if not r["winner"]]
        winners = [(i, r["scores"][key], r["winner"]) for i, r in pts if r["winner"]]
        if others:
            ax.scatter(*zip(*others), s=26, color=OTHER, edgecolors="none", zorder=3)
        lo = y_floor([r["scores"][key] for _, r in pts])
        ax.set_xlim(-0.5, len(runs_k) - 0.5)
        ax.set_ylim(lo, 1.0)
        # no label box (the PNG is transparent), so a label rises above any point it would cover, with a leader line
        half = 0.55 / (12 * 0.94 / len(runs_k))   # ~0.55 in, half a label's width, in runs
        for i, v, name in winners:
            ax.scatter([i], [v], s=70, color=WINNER, edgecolors="none", zorder=4)
            top_v = max([v] + [w for j, r in pts if abs(j - i) <= half for w in [r["scores"][key]]])
            ty = top_v + 0.035 * (1.0 - lo)
            ax.annotate(name, (i, v), xytext=(i, ty), textcoords="data", ha="center", va="bottom", fontsize=8,
                        color=INK, weight="bold", zorder=5,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=4) if top_v > v else None)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.grid(color=GRID, lw=1)
        ax.set_axisbelow(True)
        ticks = [i for i, r in enumerate(runs_k) if i == 0 or r["n"] % 10 == 0]
        ax.set_xticks(ticks, [runs_k[i]["n"] for i in ticks])
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_xlabel("run #", loc="right")
        ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, color=WINNER, label="stage winner (locked)"),
                           Line2D([], [], ls="", marker="o", ms=5, color=OTHER, label="other run")],
                  loc="upper left", bbox_to_anchor=(0, -0.07), ncol=2, frameon=False, labelcolor=INK2)
        fig.text(0.05, 0.955, f"{label} by run", fontsize=13, weight="bold", color=INK)
        fig.text(0.99, 0.955, f"{split} split · dashed line = new question file, not comparable across it",
                 ha="right", color=INK2)
        path = out_dir / f"runs_{key}.png"
        fig.savefig(path, transparent=True)
        plt.close(fig)
        paths.append(path)
    return paths


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>journal-rag runs</title>
<style>
.viz-root { color-scheme: light; --page:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7;
  --axis:#c2c2c2; --band:#f3f3f3; --winner:#257de0; --other:#8f8f8f; --ring:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --page:#0b0b0b; --surface:#191919;
  --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --band:#222222; --winner:#338ced; --other:#6e6e6e;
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
.row { display:flex; gap:20px; flex-wrap:wrap; align-items:center; color:var(--ink2); font-size:13px; margin-bottom:8px; }
.key { display:inline-flex; align-items:center; gap:6px; }
.dot { display:inline-block; border-radius:50%; }
svg { display:block; width:100%; height:auto; overflow:visible; }
svg text { fill:var(--ink2); font-size:11px; font-variant-numeric:tabular-nums; }
svg text.wl { fill:var(--ink); font-size:10px; paint-order:stroke; stroke:var(--surface); stroke-width:3px; }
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
<div class="row">
  <span class="key"><span class="dot" style="width:12px;height:12px;background:var(--winner)"></span>stage winner (locked)</span>
  <span class="key"><span class="dot" style="width:8px;height:8px;background:var(--other)"></span>other run</span>
  <label><input type="checkbox" id="old"> show the October runs (old question set)</label>
</div>
<svg id="chart" viewBox="0 0 1150 440" role="img" aria-labelledby="title"></svg>
<details><summary>Table</summary><table id="table"></table></details>
</div><div class="tip" id="tip"></div></div>
<script>
const ALL = __RUNS__, METRICS = __METRICS__, OLD = __OLD__;
const oldBox = document.getElementById("old"); oldBox.checked = __SHOW_OLD__;
let SHOWN = oldBox.checked ? ALL : ALL.filter(r => r.stage !== OLD);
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
  // from the first stage with a score for this metric (judge accuracy exists for answer runs only)
  const first = SHOWN.find(r => r.scores[metric] !== null);
  const RUNS = first ? SHOWN.slice(SHOWN.findIndex(r => r.stage === first.stage)) : SHOWN;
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
  // other runs first, winners drawn on top with their label
  [...pts.filter(r => !r.winner), ...pts.filter(r => r.winner)].forEach(r => {
    const cx = xi(r.i), cy = y(r.scores[metric]);
    el("circle", {cx, cy, r: r.winner ? 6 : 4, fill: r.winner ? "var(--winner)" : "var(--other)",
                  stroke: "var(--surface)", "stroke-width": 2});
    if (r.winner) { const t = el("text", {x: cx, y: cy - 11, "text-anchor": "middle", class: "wl"});
                    t.textContent = r.winner; }
    const hit = el("circle", {cx, cy, r: 10, fill: "transparent", style: "cursor:default"});
    hit.addEventListener("mousemove", e => {
      tip.innerHTML = `<b>${pct(r.scores[metric])}</b> ${label}<br>`
        + (r.winner ? `<b style="font-size:12px">stage winner: ${r.winner}</b><br>` : "")
        + `<span class="k">run ${r.n} · ${r.stage}</span><br>`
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
oldBox.onchange = () => { SHOWN = oldBox.checked ? ALL : ALL.filter(r => r.stage !== OLD); draw(); };
const table = document.getElementById("table");
table.innerHTML = "<tr><th>#</th><th>stage</th><th>winner</th><th>run</th><th>questions</th>"
  + METRICS.map(m => `<th>${m[1]}</th>`).join("") + "<th>settings</th></tr>"
  + ALL.map(r => `<tr><td>${r.n}</td><td>${r.stage}</td><td>${r.winner}</td><td>${r.run_id || r.ts}</td>`
    + `<td>${r.qfile}</td>` + METRICS.map(m => `<td>${r.scores[m[0]] === null ? "" : pct(r.scores[m[0]])}</td>`).join("")
    + `<td>${Object.values(r.settings).join(" · ")}</td></tr>`).join("");
draw();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--old", action="store_true", help="include the October runs (old question set)")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    runs = load_runs(args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.out_dir / "runs.html"
    html_path.write_text(PAGE.replace("__RUNS__", json.dumps(runs)).replace("__METRICS__", json.dumps(METRICS))
                         .replace("__OLD__", json.dumps(STAGES[0][1])).replace("__SHOW_OLD__", json.dumps(args.old))
                         .replace("__SPLIT__", args.split))
    shown = [r for r in runs if args.old or r["stage"] != STAGES[0][1]]
    png_paths = write_pngs(shown, args.out_dir, args.split)
    print(f"{len(shown)} runs ({len(runs)} with the October ones)")
    for p in [html_path, *png_paths]:
        print(f"  {p}")
    if not args.no_open:
        webbrowser.open(html_path.resolve().as_uri())


if __name__ == "__main__":
    main()
