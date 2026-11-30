"""
Evaluation. `uv run python main.py evaluate` (this file, or evaluate.ipynb)

The template only runs every case in eval/cases.csv through the pipeline and
reports review rate per kind, latency and cost. On top of it:

  1. each component on its own, read back from what train.py measured on its test set;
  2. `is_correct()` for the end-to-end result, and the same rule applied to the
     baseline (X mute words, the `baseline` column): eval/comparison.csv;
  3. an LLM judge on the fact-check agent's free-text verdicts, checked against our
     labels in eval/human_labels.csv (judge.py; the judge's labels: eval/judge_labels.csv).

Everything reported is written into eval/, so the numbers in REPORT.md can be traced back.
"""

import csv
import json
import time
from pathlib import Path

import pandas as pd

import env
import judge
import pipeline

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"


def is_correct(case: dict, result: dict) -> bool | None:
    """`expected` is a decision (show / blur / hide) or a label (flag / good).

    A flag post (a claim worth checking or a disturbing image) is handled correctly
    if it is not shown as is; a good post if it is not hidden (a blur costs the user a glance, not the post).
    """
    expected, got = case["expected"].strip().lower(), result["outputs"]["fusion"]["decision"]
    if expected in {"show", "blur", "hide"}:
        return got == expected
    if expected == "flag":
        return got != "show"
    if expected == "good":
        return got != "hide"
    return None


def main() -> None:
    env.load_env()
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        rows.append({
            "id": case["id"],
            "kind": case["kind"].strip().lower(),
            "review": result["review"],
            "correct": is_correct(case, result),
            "latency_s": round(time.perf_counter() - started, 3),
            "tokens": result["tokens"],
            "cost_eur": result["cost_eur"],
            "outputs": result["outputs"],
        })
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(results)} cases).\n")

    by_kind = results.groupby("kind").agg(
        cases=("id", "count"),
        sent_to_review=("review", "mean"),
        correct=("correct", "mean"),
        median_latency_s=("latency_s", "median"),
        mean_cost_eur=("cost_eur", "mean"),
    )
    print(by_kind.round(3).to_string())
    print(f"\nTotal cost of this run: €{results['cost_eur'].sum():.4f}, {results['tokens'].sum()} tokens.")

    # 1. Each component on its own, on its own test data (train.py computed these; we read them back).
    print("\n== Components, on their own test sets (from train.py)")
    claim_results = ROOT / "artifacts" / "claim_results.csv"
    if claim_results.is_file():
        print("Claim worth checking, CheckThat! 2023 test (736 posts):")
        print(pd.read_csv(claim_results).round(3).to_string(index=False))
    settings_file = ROOT / "artifacts" / "models" / "config.json"
    if settings_file.is_file():
        s = json.loads(settings_file.read_text())
        if s.get("has_disturbing_probe"):
            print(f"\nDisturbing image, UnsafeBench test ({s['disturbing_n_test']} images): AUC {s['disturbing_auc_test']:.3f}, "
                  f"average precision {s['disturbing_ap_test']:.3f}, recall {s['disturbing_recall_at_false_alarm_rate']:.1%} "
                  f"at {s['disturbing_false_alarm_rate']:.0%} false alarms (threshold {s['t_disturbing']:.2f}).")

    # 2. The baseline (X mute words, the `baseline` column) on the same cases, with the same rule.
    by_id = {c["id"]: c for c in cases}
    results["baseline_correct"] = [is_correct(by_id[i], {"outputs": {"fusion": {"decision": by_id[i]["baseline"].strip().lower()}}})
                                   for i in results["id"]]
    comparison = results.groupby("kind").agg(cases=("id", "count"), product_correct=("correct", "mean"),
                                              baseline_correct=("baseline_correct", "mean"), sent_to_review=("review", "sum"))
    comparison.loc["all"] = [len(results), results["correct"].mean(), results["baseline_correct"].mean(), results["review"].sum()]
    comparison.to_csv(ROOT / "eval" / "comparison.csv")
    results.to_csv(RESULTS, index=False)
    print("\n== Product against the baseline (mute words), share of cases handled correctly")
    print(comparison.round(3).to_string())
    print("Wrong cases (product):", ", ".join(results.loc[results["correct"] == False, "id"]) or "none")  # noqa: E712

    # 3. LLM judge on the fact-check agent's verdicts (free text), against our own labels.
    print("\n== LLM judge on the fact-check agent's verdicts")
    report = judge.agreement()
    if report:
        print(f"{report['n']} verdicts labelled by us and by the judge: agreement {report['accuracy']:.0%}, "
              f"Cohen's kappa {report['kappa']:.2f}.")
        print("Rows: our label. Columns: the judge's.")
        print(pd.DataFrame(report["table"]).T.to_string())
        print("Disagreements:", ", ".join(report["disagreements"]) or "none")
        runs = pd.DataFrame(judge._read(judge.RUNS))
        if not runs.empty:
            checked = runs[runs["verdict"] != "not_checked"]
            print(f"\nAgent verdicts: {checked['verdict'].value_counts().to_dict()}. Mean per check: "
                  f"{pd.to_numeric(checked['tokens']).mean():.0f} tokens, €{pd.to_numeric(checked['cost_eur']).mean():.4f}, "
                  f"{pd.to_numeric(checked['latency_s']).mean():.1f} s.")


if __name__ == "__main__":
    main()
