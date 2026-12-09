"""plots.py - study charts from eval/results.csv and eval/per_question, as transparent PNGs in eval/plots/.

    uv run python -m journal_rag.evals.plots                 # dev split, every chart that has data
    uv run python -m journal_rag.evals.plots --only ties heatmap

    embedder_size   context recall within the budget against embedder size on disk, per chunk size (stage 1)
    llm_size        judge accuracy against answer-model parameters, one point per chunk x budget cell (stage 4)
    ties            each configuration's gap to its stage's best, with the paired-bootstrap 95% interval (compare.py)
    heatmap         judged runs x questions: y or not y, questions grouped by category and sorted by how often y
    budget_curve    context recall against ~tokens sent (k_final x mean chunk length), per chunk size, with the ceiling
    speed_tokens    judge accuracy against seconds per reply and reply tokens, and context recall against search time
                    (only runs logged after evaluate started recording speed; skipped until there are some)

Stage and winner labels come from plot_runs (STAGES, WINNERS). Settings, ids and scores only (no note text).
"""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from journal_rag.config import LOGGED_KEYS, OLD_ROW_DEFAULTS, RESULTS_PATH
from journal_rag.evals.compare import canon, load_scores, paired_bootstrap
from journal_rag.evals.plot_runs import (
    AXIS,
    BAND,
    GRID,
    INK,
    INK2,
    OTHER,
    stage_of,
    STAGES,
    WINNER,
    WINNERS,
)

# categorical slots 1-3 (blue, orange, aqua): the three that stay apart in every pair, so at most three series per chart
SERIES = ["#3a86e0", "#f47230", "#00b894"]
NUMERIC = ["chunk_tokens", "k_final", "context_budget", "budget_chunks", "context_all", "context_budget_all",
           "context_gold", "judge_acc", "model_mb", "llm_params_b", "answer_s", "reply_tokens", "prompt_tokens",
           "reply_tok_s", "search_ms"]
# KB:DECISION each stage is read with the score context.md §7 decided it by: the budget score while chunk sizes
# differ (stages 1-3), the judge for answer runs. A stage missing here gets no ties panel.
STAGE_METRIC = {"Stage 1: index": ("ctx_budget", "context recall, budget"),
                "Stage 2: search": ("ctx_budget", "context recall, budget"),
                "Stage 3: reranker": ("ctx_budget", "context recall, budget"),
                "Stage 4: answer model": ("judge_ok", "judge accuracy"),
                "Stage 5: prompt": ("judge_ok", "judge accuracy")}
SHORT = {"bge-small-en-v1.5": "bge-small", "bge-base-en-v1.5": "bge-base", "all-MiniLM-L6-v2": "MiniLM",
         "Qwen3-Embedding-0.6B": "Qwen3-Emb 0.6B", "embeddinggemma-2": "EmbeddingGemma 2"}


def load(results, split):
    df = pd.read_csv(results, dtype=str, keep_default_na=False)
    df = df[df["split"] == split].copy()
    for c in LOGGED_KEYS + ["context_budget"]:
        if c not in df.columns:
            df[c] = ""
        if c in OLD_ROW_DEFAULTS:
            df.loc[df[c] == "", c] = OLD_ROW_DEFAULTS[c]
        df[c] = df[c].map(canon)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    df["stage"] = df["timestamp"].map(stage_of)
    df["winner"] = df["run_id"].map(WINNERS).fillna("")
    df["embed"] = df["embed_model"].map(lambda m: SHORT.get(m.split("/")[-1], m.split("/")[-1]))
    return df


def cell(r):
    """Short name of an answer run: model, chunk size:k_final, and the prompt if not v1."""
    n = lambda v: "?" if pd.isna(v) else f"{v:.0f}"   # old rows may lack k_final
    return f"{r['llm_model']} {n(r['chunk_tokens'])}:{n(r['k_final'])}" + (
        f" {r['prompt_version']}" if r["prompt_version"] not in ("", "v1") else "")


# ---------- shared look (transparent PNG: mid-gray inks, see plot_runs) ----------

def setup():
    import matplotlib  # lazy, like plot_runs
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "legend.frameon": False,
                         "legend.labelcolor": INK2})
    return plt


def tidy(ax, pct_y=True, grid="y"):
    from matplotlib.ticker import PercentFormatter
    for side in ("top", "right") + (("left",) if grid == "y" else ()):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if pct_y:   # a narrow range (e.g. 76-78%) needs a decimal, or ticks repeat
        lo, hi = ax.get_ylim()
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if hi - lo < 0.05 else 0))


def titled(fig, title, subtitle):
    h = fig.get_figheight()   # placed in inches from the top, so a tall figure (ties) does not push them into the plot
    fig.text(0.01, 1 - 0.08 / h, title, fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.01, 1 - 0.34 / h, subtitle, color=INK2, va="top")


def save(fig, plt, out_dir, name):
    path = out_dir / f"{name}.png"
    fig.savefig(path, transparent=True, dpi=160)
    plt.close(fig)
    return path


# ---------- the charts ----------

def embedder_size(df, plt):
    s = df[(df["stage"] == "Stage 1: index") & df["model_mb"].notna() & df["context_budget_all"].notna()]
    if s.empty:
        return None, "no stage-1 runs with embedder sizes"
    s = s.drop_duplicates(["embed_model", "chunk_tokens"], keep="last")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.07, right=0.88, top=0.84, bottom=0.17)
    for color, (size, g) in zip(SERIES, s.groupby("chunk_tokens")):
        g = g.sort_values("model_mb")
        ax.plot(g["model_mb"], g["context_budget_all"], color=color, lw=2, marker="o", ms=7, zorder=3)
        last = g.iloc[-1]
        ax.annotate(f"{size:.0f} tokens", (last["model_mb"], last["context_budget_all"]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, weight="bold")
    w = s[s["winner"] != ""]
    ax.scatter(w["model_mb"], w["context_budget_all"], s=220, facecolors="none", edgecolors=WINNER, lw=2, zorder=4,
               label="stage winner (locked)")
    ax.set_xscale("log")
    sizes = s.drop_duplicates("embed_model").sort_values("model_mb")
    ax.set_xticks(sizes["model_mb"], [("\n\n" if i % 2 else "") + f"{e}\n{mb:,.0f} MB"
                                      for i, (e, mb) in enumerate(zip(sizes["embed"], sizes["model_mb"]))])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(sizes["model_mb"].min() / 1.3, sizes["model_mb"].max() * 1.3)
    tidy(ax)
    ax.legend(loc="lower right")
    titled(fig, "Embedder size vs context recall (stage 1)",
           f"context recall within {s['context_budget'].iloc[0]:,.0f} tokens · size = the embedder's files on disk "
           "(log scale) · one line per chunk size")
    return fig, None


def llm_size(df, plt):
    from journal_rag.core.generate import model_params_b
    s = df[(df["stage"] == "Stage 4: answer model") & df["judge_acc"].notna()].copy()
    if s.empty:
        return None, "no judged stage-4 runs"
    # runs from before llm_params_b was logged: ask Ollama, else the size in the tag (e.g. qwen3.5:9b -> 9)
    for m in s.loc[s["llm_params_b"].isna(), "llm_model"].unique():
        tag = re.search(r":e?(\d+(?:\.\d+)?)b", m)
        s.loc[s["llm_model"] == m, "llm_params_b"] = model_params_b(m) or (float(tag[1]) if tag else np.nan)
    s = s.dropna(subset=["llm_params_b"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.16)
    for m, g in s.groupby("llm_model"):
        x0 = g["llm_params_b"].iloc[0]
        xs = x0 + np.linspace(-0.12, 0.12, len(g))   # spread the cells sideways so they do not overlap
        for x, (_, r) in zip(xs, g.iterrows()):
            ax.scatter([x], [r["judge_acc"]], s=70 if r["winner"] else 28, color=WINNER if r["winner"] else OTHER,
                       zorder=4 if r["winner"] else 3)
            if r["winner"]:
                ax.annotate(r["winner"], (x, r["judge_acc"]), xytext=(x0 + 0.45, r["judge_acc"] + 0.025),
                            textcoords="data", va="center", color=INK, weight="bold", fontsize=8,
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=4))
        mean = g["judge_acc"].mean()
        ax.hlines(mean, x0 - 0.25, x0 + 0.25, color=INK, lw=2, zorder=2)
        ax.annotate(f"mean {mean:.1%}", (x0 - 0.25, mean), xytext=(-6, 0), textcoords="offset points", ha="right",
                    va="center", color=INK2, fontsize=8)
    models = s.drop_duplicates("llm_model").sort_values("llm_params_b")
    ax.set_xticks(models["llm_params_b"], [f"{m}\n{p:.1f}B" + ("\n(4B effective)" if ":e4b" in m else "")
                                           for m, p in zip(models["llm_model"], models["llm_params_b"])])
    ax.set_xlim(models["llm_params_b"].min() - 1.2, models["llm_params_b"].max() + 1.2)
    lo = max(0, int((s["judge_acc"].min() - 0.05) * 10) / 10)
    ax.set_ylim(lo, min(1, s["judge_acc"].max() + 0.08))
    tidy(ax)
    titled(fig, "Answer-model size vs judge accuracy (stage 4)",
           "one point per chunk size x budget cell; bar = the model's mean · parameters from Ollama")
    return fig, None


def config_label(r, keys):
    parts = []
    for k in keys:
        v = canon(str(r[k]))
        parts.append({"embed_model": r["embed"], "chunk_tokens": f"{v}t", "search_method": v,
                      "bm25_stem": "stem" if v == "True" else "no stem", "rerank_on": "rerank" if v == "True" else "no rerank",
                      "k_candidates": f"pool {v}", "k_final": f"k {v}", "llm_model": v,
                      "prompt_version": v, "rare_boost": "no boost" if v in ("0", "0.0") else f"boost {v}",
                      "think": "think" if v == "True" else "", "gold_context": "gold context" if v == "True" else ""
                      }.get(k, f"{k}={v}"))
    return " · ".join(p for p in parts if p)


def ties(df, plt, results_dir):
    panels = []
    for stage, (col, label) in STAGE_METRIC.items():
        s = df[df["stage"] == stage]
        if col == "judge_ok":
            s = s[s["judge_acc"].notna()]
        # KB:GOTCHA of repeated runs with the same settings keep the winner's row, else the last; keeping only the last
        # dropped stage 5's winner (the first of v14's three runs) and left the panel with no blue row
        s = s.assign(_w=s["winner"] != "").sort_values("_w", kind="stable").drop_duplicates(LOGGED_KEYS, keep="last")
        scores = {i: load_scores(results_dir, r["run_id"], col) for i, r in s.iterrows()}
        scores = {i: v for i, v in scores.items() if v is not None and len(v)}
        if len(scores) < 2:
            continue
        best = max(scores, key=lambda i: scores[i].mean())
        rows = []
        for i, sc in scores.items():
            res = (0.0, None, None) if i == best else paired_bootstrap(scores[best], sc)
            if res is not None:
                rows.append((i, *res))
        varying = [k for k in LOGGED_KEYS if s.loc[list(scores), k].nunique() > 1]
        panels.append((stage, label, s, best, sorted(rows, key=lambda t: t[1]), varying))
    if not panels:
        return None, "no stage with two or more runs that have per-question scores"
    n_rows = [len(p[4]) for p in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 1.3 + 0.24 * sum(n_rows) + 0.55 * len(panels)),
                             gridspec_kw={"height_ratios": n_rows}, squeeze=False)
    fig.subplots_adjust(left=0.39, right=0.97, top=1 - 1.35 / fig.get_figheight(), bottom=0.5 / fig.get_figheight(),
                        hspace=0.9 / max(1, len(panels)) + 0.25)
    for ax, (stage, label, s, best, rows, varying) in zip(axes[:, 0], panels):
        for y, (i, d, lo, hi) in enumerate(rows):
            r = s.loc[i]
            color = WINNER if r["winner"] else (INK if i == best else OTHER)
            if lo is not None:
                ax.hlines(y, 100 * lo, 100 * hi, color=color, lw=2, alpha=0.6 if not r["winner"] else 1)
            ax.scatter([100 * d], [y], s=50 if r["winner"] or i == best else 26, color=color, zorder=3)
            tag = " (best)" if i == best else ("" if lo is None or lo <= 0 <= hi else "  behind")
            ax.annotate(tag, (100 * (hi if hi is not None else d), y), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK2, fontsize=8)
        ax.set_yticks(range(len(rows)), [config_label(s.loc[i], varying) for i, *_ in rows])
        for t, (i, *_) in zip(ax.get_yticklabels(), rows):
            if s.loc[i, "winner"]:
                t.set_color(WINNER)
                t.set_fontweight("bold")
        ax.axvline(0, color=INK2, lw=1)
        ax.invert_yaxis()
        tidy(ax, pct_y=False, grid="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{stage} · {label} · best {scores_mean(results_dir, s.loc[best], STAGE_METRIC[stage][0]):.1%}",
                     loc="left", color=INK, fontsize=10, weight="bold")
    axes[-1, 0].set_xlabel("points behind the stage's best (best − this run); bar = 95% interval")
    titled(fig, "Ties: each configuration against its stage's best",
           "paired bootstrap over questions, as compare.py · a bar that crosses 0 is a tie · blue = the stage's "
           "winner")
    return fig, None


def scores_mean(results_dir, r, col):
    s = load_scores(results_dir, r["run_id"], col)
    return float("nan") if s is None else s.mean()


def heatmap(df, plt, results_dir):
    judged = df[df["judge_acc"].notna() & (df["run_id"] != "")]
    if judged.empty:
        return None, "no judged runs"
    judged = judged[judged["questions_sha"] == judged["questions_sha"].iloc[-1]]   # one question file
    cols, verdicts, meta = [], {}, None
    for _, r in judged.iterrows():
        path = results_dir / "per_question" / f"{r['run_id']}.csv"
        if not path.exists():
            continue
        pq = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("id")
        if "judge_ok" not in pq.columns:
            continue
        verdicts[r["run_id"]] = pd.to_numeric(pq["judge_ok"], errors="coerce")
        cols.append(r)
        meta = pq[["category"] + (["source"] if "source" in pq.columns else [])] if meta is None else meta
    # KB:GOTCHA unanswerable questions have a blank category in per-question files (only the answer stage scores them)
    meta = meta.assign(category=meta["category"].replace("", "unanswerable"))
    if not cols:
        return None, "no per-question judge verdicts"
    v = pd.DataFrame(verdicts)   # questions x runs
    meta = meta.reindex(v.index)
    order = (v.assign(_y=v.sum(axis=1), _c=meta["category"])
               .sort_values(["_c", "_y"], ascending=[True, False]).index)
    v, meta = v.loc[order], meta.loc[order]
    runs = pd.DataFrame(cols)
    fig, ax = plt.subplots(figsize=(14, 1.9 + 0.3 * len(runs)))
    fig.subplots_adjust(left=0.16, right=0.93, top=1 - 1.15 / fig.get_figheight(), bottom=0.75 / fig.get_figheight())
    from matplotlib.colors import ListedColormap
    grid = v.T.to_numpy()
    ax.imshow(np.where(np.isnan(grid), np.nan, grid), cmap=ListedColormap([BAND, WINNER]), vmin=0, vmax=1,
              aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(runs)), [cell(r) for _, r in runs.iterrows()])
    for t, (_, r) in zip(ax.get_yticklabels(), runs.iterrows()):
        if r["winner"]:
            t.set_fontweight("bold")
    for y, (_, r) in enumerate(runs.iterrows()):
        ax.text(len(v) + 0.6, y, f"{r['judge_acc']:.0%}", va="center", color=INK2, fontsize=8)
    ax.set_xticks(range(len(v)), v.index, rotation=90, fontsize=5.5)
    cats = meta["category"].tolist()
    start = 0
    for k in range(1, len(cats) + 1):
        if k == len(cats) or cats[k] != cats[start]:
            if k < len(cats):
                ax.axvline(k - 0.5, color=INK2, lw=1.2)
            ax.text((start + k - 1) / 2, -0.8, f"{cats[start]} ({k - start})", ha="center", va="bottom", color=INK,
                    weight="bold", fontsize=8)
            start = k
    if "source" in meta.columns:   # human-written questions marked under the grid
        for x, src in enumerate(meta["source"]):
            if src == "human":
                ax.plot([x - 0.4, x + 0.4], [len(runs) - 0.5 + 0.35] * 2, color=INK2, lw=2, clip_on=False)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    never, always = int((v.sum(axis=1) == 0).sum()), int((v.sum(axis=1) == v.notna().sum(axis=1)).sum())
    titled(fig, "Which questions pass, run by run (judge y)",
           f"blue = judged y · {len(runs)} runs on question file {judged['questions_sha'].iloc[-1][:8]} · "
           f"{never} questions never y, {always} always y · sorted by how often y within each category · "
           "dash under a column = human-written · right = run's judge accuracy")
    return fig, None


def budget_curve(df, plt):
    win = df[df["winner"] != ""]
    if win.empty:
        return None, "no winners"
    lock = win.iloc[-1]   # the latest winner's retrieval settings
    # KB:GOTCHA this pools every question file since stage 0: they share key phrases (only list references changed),
    # which is all context recall reads. A later key-phrase edit would mix scores here.
    same = (df[["embed_model", "search_method", "rerank_on"]] == lock[["embed_model", "search_method", "rerank_on"]]).all(axis=1)
    s = df[same & (df["stage"] != STAGES[0][1])].dropna(subset=["context_all", "budget_chunks", "context_budget"])
    s = s.drop_duplicates(["chunk_tokens", "k_final"], keep="last")
    if s.empty:
        return None, "no runs with the locked retrieval settings"
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(left=0.07, right=0.90, top=0.86, bottom=0.11)
    for n, (color, (size, g)) in enumerate(zip(SERIES, s.groupby("chunk_tokens"))):
        per_chunk = (g["context_budget"] / g["budget_chunks"]).median()   # mean tokens of one chunk of this size
        g = g.assign(tokens=g["k_final"] * per_chunk).sort_values("tokens")
        ax.plot(g["tokens"], g["context_all"], color=color, lw=2, marker="o", ms=6, zorder=3,
                label=f"{size:.0f}-token chunks (~{per_chunk:.0f} tokens each)")
        for _, r in g.iterrows():   # k under the first series' points, over the others', so neighbours do not collide
            ax.annotate(f"k {r['k_final']:.0f}", (r["tokens"], r["context_all"]), xytext=(0, -13 if n == 0 else 7),
                        textcoords="offset points", ha="center", color=INK2, fontsize=7.5)
        last = g.iloc[-1]
        ax.annotate(f"{size:.0f}", (last["tokens"], last["context_all"]), xytext=(9, 9), textcoords="offset points",
                    va="center", color=INK, weight="bold", fontsize=9)
    ax.set_xscale("log")
    ticks = [t for t in (500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000)
             if s["k_final"].min() * 100 <= t <= s["k_final"].max() * 400]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ceiling = s["context_gold"].dropna()
    if len(ceiling):
        from matplotlib.transforms import blended_transform_factory
        ax.axhline(ceiling.iloc[-1], color=INK2, lw=1, ls=(0, (4, 4)))
        ax.text(0.01, ceiling.iloc[-1], f"  ceiling {ceiling.iloc[-1]:.1%}: every phrase is in the gold notes",
                transform=blended_transform_factory(ax.transAxes, ax.transData), va="bottom", color=INK2, fontsize=8)
    ax.legend(loc="lower right")
    ax.set_xlabel("≈ tokens sent to the answer model (k_final × mean chunk length, log scale)")
    tidy(ax)
    titled(fig, "Context recall vs how much text is sent",
           f"{lock['embed']}, {lock['search_method']}, reranker {'on' if lock['rerank_on'] == 'True' else 'off'} · "
           "all key phrases in the passages sent · k = passages")
    return fig, None


def latest_file(d):
    """Rows on the question file of the last row: scores on different question files are not comparable."""
    return d[d["questions_sha"] == d["questions_sha"].iloc[-1]] if len(d) else d


def speed_tokens(df, plt):
    a = latest_file(df.dropna(subset=["answer_s", "judge_acc"]))
    t = latest_file(df.dropna(subset=["reply_tokens", "judge_acc"]))
    r = latest_file(df.dropna(subset=["search_ms", "context_budget_all"])).drop_duplicates(LOGGED_KEYS, keep="last")
    panels = [p for p in (("answer_s", a, "judge_acc", "llm_model", "seconds per reply (median)"),
                          ("reply_tokens", t, "judge_acc", "llm_model", "reply tokens (mean)"),
                          ("search_ms", r, "context_budget_all", "search_method", "search ms per question (median)"))
              if len(p[1])]
    if not panels:
        return None, "no run has logged speed or tokens yet (evaluate logs them from now on)"
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.8), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.14, wspace=0.32)
    for ax, (x, s, y, by, xlabel) in zip(axes[0], panels):
        # color by model (or search method): the first three get a hue, any more are gray
        groups = list(dict.fromkeys(s[by]))
        for g in groups:
            sub = s[s[by] == g]
            color = SERIES[groups.index(g)] if groups.index(g) < len(SERIES) else OTHER
            rr = sub["rerank_on"] == "True" if by == "search_method" else pd.Series(False, index=sub.index)
            ax.scatter(sub.loc[~rr, x], sub.loc[~rr, y], s=34, color=color, zorder=3, label=g)
            if rr.any():   # reranked runs hollow
                ax.scatter(sub.loc[rr, x], sub.loc[rr, y], s=34, facecolors="none", edgecolors=color, lw=1.5,
                           zorder=3, label=f"{g} + rerank")
        for _, w in s[s["winner"] != ""].iterrows():
            ax.scatter([w[x]], [w[y]], s=180, facecolors="none", edgecolors=INK, lw=1.2, zorder=4)
            ax.annotate(w["winner"], (w[x], w[y]), xytext=(9, 7), textcoords="offset points", color=INK,
                        weight="bold", fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("judge accuracy" if y == "judge_acc" else "context recall, budget")
        ax.legend(loc="best", fontsize=8)
        tidy(ax, grid="both")
    titled(fig, "Speed and tokens vs quality",
           "one point per run on the latest question file, logged since speed tracking began · ringed = stage winner"
           " · times depend on what else the laptop is doing")
    return fig, None


CHARTS = ["embedder_size", "llm_size", "ties", "heatmap", "budget_curve", "speed_tokens"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--results", type=Path, default=RESULTS_PATH, help="default: eval/results.csv")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_PATH.parent / "plots")
    ap.add_argument("--only", nargs="+", choices=CHARTS)
    args = ap.parse_args()
    df = load(args.results, args.split)
    plt = setup()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = args.results.parent
    makers = {"embedder_size": lambda: embedder_size(df, plt), "llm_size": lambda: llm_size(df, plt),
              "ties": lambda: ties(df, plt, results_dir), "heatmap": lambda: heatmap(df, plt, results_dir),
              "budget_curve": lambda: budget_curve(df, plt), "speed_tokens": lambda: speed_tokens(df, plt)}
    for name in args.only or CHARTS:
        fig, why = makers[name]()
        print(f"  {save(fig, plt, args.out_dir, name)}" if fig is not None else f"  {name}: skipped, {why}")


if __name__ == "__main__":
    main()
