"""Re-score saved predictions with the calculator check (calc_check.py). No GPU needed.

    python scripts/rescore_calculator.py

Writes results/summary_calculator.csv: each run before and after the check, how many verdicts the check
fixed and broke, and an exact McNemar test on those verdict changes.
"""
import csv
import os
import sys
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from calc_check import verify          # noqa: E402
from eval_core import parse, score     # noqa: E402

RUNS = [  # (model, test set, predictions file)
    ("base", "generated", "predictions_final_baseline_qwen3-4b.csv"),
    ("v2", "generated", "predictions_final_v2_finetuned.csv"),
    ("v3", "generated", "predictions_v3__test.csv"),
    ("base", "layouts", "predictions_base__test_layouts.csv"),
    ("v2", "layouts", "predictions_v2__test_layouts.csv"),
    ("v3", "layouts", "predictions_v3__test_layouts.csv"),
    ("base", "real-world", "predictions_base__realworld_test.csv"),
    ("v2", "real-world", "predictions_v2__realworld_test.csv"),
    ("v3", "real-world", "predictions_v3__realworld_test.csv"),
]
KEYS = ["verdict_acc", "error_type_acc", "value_acc", "false_alarm_rate", "miss_rate"]


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main():
    out = []
    for model, test, fname in RUNS:
        rows = list(csv.DictReader(open(os.path.join(ROOT, "results", fname), encoding="utf-8")))
        gold = [r["completion"] for r in rows]
        types = [r["error_type"] for r in rows]
        before = [r["prediction"] or "" for r in rows]
        checked = [verify(r["prompt"], p, parse) for r, p in zip(rows, before)]
        after = [c[0] for c in checked]
        m0, r0 = score(gold, before, types)
        m1, r1 = score(gold, after, types)
        fixed = sum((not a["verdict_ok"]) and b["verdict_ok"] for a, b in zip(r0, r1))
        broke = sum(a["verdict_ok"] and not b["verdict_ok"] for a, b in zip(r0, r1))
        row = dict(model=model, test_set=test, n=len(rows),
                   steps_flagged=sum(c[1]["flagged"] for c in checked),
                   answers_changed=sum(c[1]["changed"] for c in checked),
                   verdicts_fixed=fixed, verdicts_broken=broke, mcnemar_p=f"{mcnemar(fixed, broke):.2g}")
        for k in KEYS:
            row[k + "_before"], row[k + "_after"] = m0[k], m1[k]
        out.append(row)
        print(f"{model:4s} {test:10s} verdict {m0['verdict_acc']} -> {m1['verdict_acc']}   "
              f"type {m0['error_type_acc']} -> {m1['error_type_acc']}   value {m0['value_acc']} -> {m1['value_acc']}   "
              f"false alarms {m0['false_alarm_rate']} -> {m1['false_alarm_rate']}   misses {m0['miss_rate']} -> {m1['miss_rate']}   "
              f"(fixed {fixed}, broke {broke}, p={row['mcnemar_p']})")
    with open(os.path.join(ROOT, "results", "summary_calculator.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
