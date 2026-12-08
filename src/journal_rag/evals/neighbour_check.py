"""neighbour_check.py - do the chunks sent repeat each other, and would sending neighbours help? (§7, gate for v6)

Search only: no answer model is called. Run it yourself, on the dev split:
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.neighbour_check
Prints ids, counts and scores only.

Part 1, repeats: in the top k_final chunks that generation sends (not collapsed to one per note), how many come from
the same note as another, how many are neighbours (consecutive chunks of a note, which share the overlap), how many
embedder tokens merging neighbours would free, and how many are word-for-word copies of an earlier chunk.

Part 2, context recall (every key phrase present, as evaluate's ctx_all) of three ways to fill the same token budget:
    top chunks   ranked chunks as they are (today's path at the k_final budget)
    merged       ranked chunks, neighbours from one note joined into one passage, overlap kept once
    +-1 window   each ranked chunk with the chunk before and after it in its note, joined the same way
Budgets per question: the tokens of its top k_final chunks (what is sent today) and of its top 2 x k_final.
Rows split by the router label saved in an answer run (--routes-from): questions routed to list already get their
whole top note, so a neighbour variant would change only the rest.
"""
import argparse

import pandas as pd

from journal_rag.config import load_config, PER_QUESTION_DIR
from journal_rag.core.embed import load_index
from journal_rag.core.generate import join_chunks
from journal_rag.core.search import search
from journal_rag.evals.evaluate import K_MAX, load_questions, phrases_of
from journal_rag.evals.prep_questions import UNANSWERABLE
from journal_rag.evals.textnorm import norm, phrase_in

V5_RUN = "20261202T213142"


class Passages:
    """Chunk rows -> passage texts and token counts, merging consecutive chunks of a note when asked."""

    def __init__(self, chunks, count_tokens):
        self.chunks, self.count_tokens, self.cache = chunks, count_tokens, {}
        num = chunks["chunk_id"].str.rsplit("#", n=1).str[1].astype(int)
        self.place = {}
        self.order = {}
        for nid, rows in chunks.groupby("note_id").groups.items():
            self.order[nid] = sorted(rows, key=lambda i: num[i])
            for k, i in enumerate(self.order[nid]):
                self.place[i] = (nid, k)

    def window(self, i, width=1):
        nid, k = self.place[i]
        return tuple(self.order[nid][max(0, k - width):k + width + 1])

    def neighbours(self, i, j):
        (a, x), (b, y) = self.place[i], self.place[j]
        return a == b and abs(x - y) == 1

    def runs(self, rows, merge):
        """Passages of a selection: each chunk alone, or runs of consecutive chunks of one note (in note order)."""
        if not merge:
            return [(i,) for i in rows]
        out = []
        for i in sorted(rows, key=lambda i: self.place[i]):
            if out and self.neighbours(out[-1][-1], i):
                out[-1] = out[-1] + (i,)
            else:
                out.append((i,))
        return out

    def passage(self, run):
        if run not in self.cache:
            text = join_chunks([self.chunks.at[i, "text"] for i in run])
            self.cache[run] = (text, self.count_tokens(text))
        return self.cache[run]

    def cost(self, rows, merge):
        return sum(self.passage(r)[1] for r in self.runs(rows, merge))

    def text(self, rows, merge):
        return "\n\n".join(self.passage(r)[0] for r in self.runs(rows, merge))

    def fill(self, steps, budget, merge):
        """Add each step's rows in order while the passages fit in budget tokens; always the first step."""
        sel = []
        for step in steps:
            new = sel + [i for i in step if i not in sel]
            if sel and self.cost(new, merge) > budget:
                break
            sel = new
        return sel


def repeats(p, top):
    """Part 1 figures for one question's top chunks."""
    notes = [p.place[i][0] for i in top]
    texts = [norm(p.chunks.at[i, "text"]) for i in top]
    plain, merged = p.cost(top, False), p.cost(top, True)
    return dict(notes=len(set(notes)), shared=sum(notes.count(n) > 1 for n in notes),
                pairs=sum(p.neighbours(i, j) for a, i in enumerate(top) for j in top[a + 1:]),
                copies=sum(t in texts[:a] for a, t in enumerate(texts)), plain=plain, merged=merged)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routes-from", default=V5_RUN, metavar="RUN_ID",
                    help=f"answer run whose router labels split the results (default: the v5 run {V5_RUN})")
    args = ap.parse_args()

    cfg = load_config()
    original = cfg["questions_file"]
    q = load_questions(original.with_name("questions_clean.csv"), original)
    q = q[q["split"] == "dev"]
    route_file = PER_QUESTION_DIR / f"{args.routes_from}.csv"
    routes = pd.read_csv(route_file, dtype=str, keep_default_na=False).set_index("id")["route"]
    model, chunks, vecs = load_index(cfg)
    # KB:LIMIT tokens are the embedder's (as context_budget), not the answer model's; the same proxy for every method.
    p = Passages(chunks, lambda t: len(model.tokenizer(t, add_special_tokens=False, verbose=False)["input_ids"]))
    k = cfg["k_final"]
    print(f"dev questions {len(q)}, k_final {k}, routes from {args.routes_from}, prompt {cfg['prompt_version']}")

    rep, ctx = [], []
    for r in q.itertuples():
        hits = [i for i, _ in search(r.question, cfg, model, chunks, vecs, top_k=K_MAX, collapse=False)]
        group = "list" if routes.get(r.id, "") == "list" else "not list"
        rep.append(dict(id=r.id, group=group, **repeats(p, hits[:k])))
        keys = phrases_of(r) if r.category != UNANSWERABLE else []
        if not keys:
            continue
        gold = [n for n in r.answer_note_ids.split(";") if n]
        gold_text = "\n\n".join(chunks.loc[chunks["note_id"].isin(gold), "text"])
        row = dict(id=r.id, group=group, ceiling=all(phrase_in(x, gold_text) for x in keys))
        for name, n in (("B1", k), ("B2", 2 * k)):
            budget = p.cost(hits[:n], False)
            for method, steps, merge in (("top chunks", [(i,) for i in hits], False),
                                         ("merged", [(i,) for i in hits], True),
                                         ("+-1 window", [p.window(i) for i in hits], True)):
                text = p.text(p.fill(steps, budget, merge), merge)
                row[f"{name} {method}"] = all(phrase_in(x, text) for x in keys)
        ctx.append(row)

    rep = pd.DataFrame(rep)
    print(f"\nPart 1: repeats in the top {k} chunks sent")
    print(f"{'group':<10}{'n':>4}{'notes':>7}{'same note':>11}{'neighbour pairs':>17}{'q with pairs':>14}"
          f"{'tokens freed':>14}{'copies':>8}")
    for group, g in [*rep.groupby("group"), ("all", rep)]:
        freed = 1 - g["merged"].sum() / g["plain"].sum()
        print(f"{group:<10}{len(g):>4}{g['notes'].mean():>7.1f}{g['shared'].mean():>11.1f}{g['pairs'].mean():>17.2f}"
              f"{(g['pairs'] > 0).sum():>14}{freed:>14.1%}{g['copies'].sum():>8}")
    print("  notes, same note, neighbour pairs: means per question; same note = chunks sharing a note with another;")
    print("  tokens freed = share of tokens sent that merging neighbours saves; copies = chunks identical to an earlier one")

    ctx = pd.DataFrame(ctx)
    print(f"\nPart 2: context recall, all key phrases sent ({len(ctx)} answerable dev questions with phrases; "
          f"{(~ctx['ceiling']).sum()} cannot pass: phrases not in their gold notes)")
    print("  B1 = tokens of the top k_final chunks (sent today), B2 = tokens of the top 2 x k_final")
    groups = [(g, ctx[ctx["group"] == g]) for g in ("not list", "list")] + [("all", ctx)]
    print(f"{'budget':<8}{'method':<13}" + "".join(f"{g} (n {len(d)})".rjust(17) for g, d in groups)
          + "   not list, against B1 top chunks: gained / lost")
    base = ctx["B1 top chunks"]
    nl = ctx["group"] == "not list"
    for name in ("B1", "B2"):
        for method in ("top chunks", "merged", "+-1 window"):
            col = ctx[f"{name} {method}"]
            cells = "".join(f"{col[d.index].mean():>17.1%}" for _, d in groups)
            gained = ", ".join(ctx.loc[nl & col & ~base, "id"]) or "-"
            lost = ", ".join(ctx.loc[nl & ~col & base, "id"]) or "-"
            print(f"{name:<8}{method:<13}{cells}   + {gained}   - {lost}")


if __name__ == "__main__":
    main()
