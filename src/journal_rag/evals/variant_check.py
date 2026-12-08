"""variant_check.py - a prompt version against the current one: makes the judged dev runs either is missing, then
compares them averaged over the runs (spec §7 stage 5).

    uv run python -m journal_rag.evals.variant_check --new v14                     # base: config.yaml prompt_version, k 3
    uv run python -m journal_rag.evals.variant_check --new v14 --base v13 --k 3 --dry-run
    uv run python -m journal_rag.evals.variant_check --new v14 --no-runs           # compare the runs that exist, make none

Runs that count: dev answer runs with config.yaml's logged settings and that prompt version, on the current question
file, judged by judge_model. The latest k of each are used. Missing ones are made one at a time (evaluate --answers,
then judge; ~13 minutes each, the Mac kept awake), as pass_at_k does: running again continues where it stopped.

The report, for each version: every run's judge score, citation-check rate and median seconds per answer; the mean
judge difference with a 95% paired bootstrap over questions (each question's share of y across its runs); judge y per
run by router label and by category; questions right in every base run and no new one (and the reverse); replies
with every key phrase but judged not right (the padding sign), per run. Citation rates come from audit_replies'
re-check when eval/audit/<run>.csv exists (the current check), else from the run as saved: runs before 2026-12-07
read grouped citations ([2, 5]) the old way.

Privacy: ids, labels and scores only (eval/results.csv, eval/per_question, eval/audit).
"""
import argparse
import hashlib
import sys

import pandas as pd

from journal_rag.config import apply_overrides, git_commit, load_config
from journal_rag.evals.compare import paired_bootstrap
from journal_rag.evals.compare_runs import load_run, phrase_not_judged
from journal_rag.evals.pass_at_k import judged_and_not, make_runs

SPLIT = "dev"
K = 3   # KB:DECISION (§7 stage 5) three runs per version, as v9's and v13's checks used
AUDIT_DIR = "eval/audit"
SPEED_LIMIT_S = 5.5   # KB:SPEC (§7 stage 5, item 10) the median seconds per answer v9 was locked under


def version_cfg(version):
    cfg = load_config()
    apply_overrides(cfg, [f"prompt_version={version}"])
    return cfg


def cites_ok(run_id, row):
    """(share of replies passing the citation check, "rechecked" or "saved")."""
    try:
        audit = pd.read_csv(f"{AUDIT_DIR}/{run_id}.csv", dtype=str, keep_default_na=False)
        if "rechecked_ok" in audit.columns:
            return (audit["rechecked_ok"] == "True").mean(), "rechecked"
    except FileNotFoundError:
        pass
    try:
        return float(row.get("citations_ok", "")), "saved"
    except ValueError:
        return float("nan"), "saved"


def fmt_ids(ids):
    return ", ".join(ids) if len(ids) else "-"


def report(base_version, base_ids, new_version, new_ids):
    """Prints the comparison of two versions' judged runs."""
    runs = {v: [(r, *load_run(r)) for r in ids] for v, ids in ((base_version, base_ids), (new_version, new_ids))}
    print(f"\n{'version':<8}{'run':<17}{'commit':<15}{'judge':>7}{'cites ok':>10}{'median s':>10}")
    for v, loaded in runs.items():
        for r, pq, row in loaded:
            share, how = cites_ok(r, row)
            print(f"{v:<8}{r:<17}{row.get('commit', '?'):<15}{100 * pq['y'].mean():6.1f}%{100 * share:8.1f}% "
                  f"{'' if how == 'rechecked' else '*'}{float(row.get('answer_s') or 'nan'):>8.1f}")
    if any(cites_ok(r, row)[1] == "saved" for loaded in runs.values() for r, _, row in loaded):
        print("  * citation rate as saved by the run (no audit_replies re-check in eval/audit)")

    y = {v: pd.concat({r: pq["y"] for r, pq, _ in loaded}, axis=1).dropna() for v, loaded in runs.items()}
    common = y[base_version].index.intersection(y[new_version].index)
    yb, yn = y[base_version].loc[common], y[new_version].loc[common]
    mb, mn = yb.mean(axis=1), yn.mean(axis=1)   # each question's share of y across its version's runs
    print(f"\nmean judge: {base_version} {100 * mb.mean():.1f}%, {new_version} {100 * mn.mean():.1f}% "
          f"({len(base_ids)} and {len(new_ids)} runs, {len(common)} questions)")
    diff = paired_bootstrap(mn, mb)
    if diff:
        d, lo, hi = diff
        verdict = "tie (interval includes 0)" if lo <= 0 <= hi else (f"{new_version} better" if lo > 0
                                                                       else f"{base_version} better")
        print(f"{new_version} - {base_version}: {100 * d:+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f}): "
              f"{verdict}; {'not worse' if d >= 0 else 'worse'} on the mean")
    speeds = {v: pd.Series([float(row.get("answer_s") or "nan") for _, _, row in loaded]).median()
              for v, loaded in runs.items()}
    print(f"median seconds per answer (median over runs): {base_version} {speeds[base_version]:.1f}, "
          f"{new_version} {speeds[new_version]:.1f} (limit {SPEED_LIMIT_S})")

    first_new = runs[new_version][0][1]
    labels = {"category": first_new["category"]}
    if "route" in first_new.columns and (first_new["route"] != "").any():
        labels = {"routed as": first_new["route"].replace("", "(none)"), **labels}
    for title, group in labels.items():
        group = group.reindex(common)
        print(f"\n{title:<14}{'n':>3}  {'judge y per run':>17}")
        print(f"{'':<14}{'':>3}  {base_version:>8} {new_version:>8}")
        for g in sorted(group.dropna().unique()):
            ids = group.index[group == g]
            print(f"{g:<14}{len(ids):>3}  {yb.loc[ids].sum().mean():8.1f} {yn.loc[ids].sum().mean():8.1f}")

    lost = common[(yb.min(axis=1) == 1) & (yn.max(axis=1) == 0)]
    gained = common[(yb.max(axis=1) == 0) & (yn.min(axis=1) == 1)]
    print(f"\nright in every {base_version} run, no {new_version} run: {fmt_ids(lost)}")
    print(f"right in every {new_version} run, no {base_version} run: {fmt_ids(gained)}")

    pad = {v: [len(phrase_not_judged(pq)) for _, pq, _ in loaded] for v, loaded in runs.items()}
    print("every key phrase present but judged not right, per run: "
          + "; ".join(f"{v} {' / '.join(map(str, n))}" for v, n in pad.items()))
    print(f"\nto print this again: uv run python -m journal_rag.evals.variant_check --new {new_version} "
          f"--base {base_version} --k {max(len(base_ids), len(new_ids))} --no-runs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True, help="prompt version to check (a key of generate.VARIANTS)")
    ap.add_argument("--base", help="prompt version to compare with (default: config.yaml prompt_version)")
    ap.add_argument("--k", type=int, default=K, help=f"judged runs per version (default {K})")
    ap.add_argument("--dry-run", action="store_true", help="show the runs that count and what is missing")
    ap.add_argument("--no-runs", action="store_true", help="make no runs; compare the judged ones that exist")
    args = ap.parse_args()
    from journal_rag.core.generate import variant

    base = args.base or load_config()["prompt_version"]
    if base == args.new:
        sys.exit(f"--new and --base are both {base}.")
    cfgs = {v: version_cfg(v) for v in (base, args.new)}
    for cfg in cfgs.values():
        variant(cfg)   # an unknown version stops here
    clean = cfgs[base]["questions_file"].with_name("questions_clean.csv")
    q_hash = hashlib.sha256(clean.read_bytes()).hexdigest()[:12]   # the hash evaluate logs

    ids = {}
    for v, cfg in cfgs.items():
        judged, unjudged = judged_and_not(cfg, q_hash, SPLIT)
        print(f"{v}: {len(judged)} judged dev run(s)" + (f" ({', '.join(judged)})" if judged else "")
              + (f", {len(unjudged)} not judged" if unjudged else "") + f"; {max(args.k - len(judged), 0)} to make")
        ids[v] = judged
    if args.dry_run:
        return
    if not args.no_runs:
        if any(len(j) < args.k for j in ids.values()) and git_commit().endswith("+dirty"):
            print("WARNING: tracked files differ from the last commit; new rows will log '+dirty'.", file=sys.stderr)
        for v, cfg in cfgs.items():
            if len(ids[v]) < args.k:
                print(f"\n=== {v}")
                ids[v] = make_runs(cfg, q_hash, SPLIT, args.k, [f"prompt_version={v}"])
    if not all(ids.values()):
        sys.exit("a version has no judged runs to compare.")
    report(base, ids[base][-args.k:], args.new, ids[args.new][-args.k:])


if __name__ == "__main__":
    main()
