"""Re-score saved predictions and test whether the fine-tuned model beats the baseline.

    python scripts/rescore.py results/predictions_final_baseline_qwen3-4b.csv results/predictions_final_v2_finetuned.csv
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import eval_core  # noqa: E402


def load(path):
    d = pd.read_csv(path)
    d["prediction"] = d["prediction"].fillna("")
    m, rows = eval_core.score(list(d.completion), list(d.prediction), list(d.error_type))
    return d, m, rows


def exact_mcnemar(a, b):
    """Two-sided exact McNemar test on paired correct/incorrect outcomes."""
    fixed = int((~a & b).sum())
    broken = int((a & ~b).sum())
    n, k = fixed + broken, min(fixed, broken)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return fixed, broken, p


if __name__ == "__main__":
    base_path, model_path = sys.argv[1], sys.argv[2]
    db, mb, rb = load(base_path)
    dm, mm, rm = load(model_path)
    assert (db.prompt == dm.prompt).all(), "the two files must hold the same test rows in the same order"
    keys = ["format_ok", "verdict_acc", "error_type_acc", "value_acc", "false_alarm_rate", "miss_rate"]
    print(pd.DataFrame({"baseline": [mb[k] for k in keys], "model": [mm[k] for k in keys]}, index=keys))
    for key in ["verdict_ok", "value_ok"]:
        a = np.array([r[key] for r in rb], dtype=bool)
        b = np.array([r[key] for r in rm], dtype=bool)
        fixed, broken, p = exact_mcnemar(a, b)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(a), (5000, len(a)))
        lo, hi = np.percentile(b[idx].mean(1) - a[idx].mean(1), [2.5, 97.5]) * 100
        print(f"{key}: fixed {fixed}, broken {broken}, exact McNemar p = {p:.1e}, gain 95% CI [{lo:.1f}, {hi:.1f}] points")
