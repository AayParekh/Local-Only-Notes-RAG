"""variant_check.py: two versions' judged runs compared, averaged over runs (made-up runs, no models)."""
import pandas as pd

from journal_rag.evals import compare_runs, variant_check


def write_run(dirs, run_id, version, ys, routes, answer_s):
    pq_dir, results = dirs
    pd.DataFrame({"id": [f"q{i}" for i in range(len(ys))], "category": ["fact"] * len(ys), "correct": "False",
                  "route": routes, "judge_ok": [str(y) for y in ys]}).to_csv(pq_dir / f"{run_id}.csv", index=False)
    row = pd.DataFrame([{"run_id": run_id, "prompt_version": version, "commit": "abc", "judge_acc": sum(ys) / len(ys),
                         "citations_ok": 0.5, "answer_s": answer_s, "questions_sha": "h"}])
    row.to_csv(results, mode="a", header=not results.exists(), index=False)


def test_report_averages_over_runs(tmp_path, monkeypatch, capsys):
    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    results = tmp_path / "results.csv"
    monkeypatch.setattr(compare_runs, "PER_QUESTION_DIR", pq_dir)
    monkeypatch.setattr(compare_runs, "RESULTS_PATH", results)
    monkeypatch.setattr(variant_check, "AUDIT_DIR", str(tmp_path / "audit"))
    routes = ["fact", "fact", "opinion", "opinion"]
    write_run((pq_dir, results), "b1", "v1", [1, 1, 0, 0], routes, 4.0)
    write_run((pq_dir, results), "b2", "v1", [1, 0, 0, 0], routes, 5.0)
    write_run((pq_dir, results), "n1", "v2", [1, 1, 1, 1], routes, 6.0)
    write_run((pq_dir, results), "n2", "v2", [1, 0, 1, 0], routes, 6.0)
    variant_check.report("v1", ["b1", "b2"], "v2", ["n1", "n2"])
    out = capsys.readouterr().out
    assert "mean judge: v1 37.5%, v2 75.0% (2 and 2 runs, 4 questions)" in out
    assert "v2 - v1: +37.5 points" in out
    assert "median seconds per answer (median over runs): v1 4.5, v2 6.0" in out
    assert "right in every v2 run, no v1 run: q2" in out and "right in every v1 run, no v2 run: -" in out
    assert ["opinion", "2", "0.0", "1.5"] in [line.split() for line in out.splitlines()]
    assert "* citation rate as saved" in out
