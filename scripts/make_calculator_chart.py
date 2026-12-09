"""Draw assets/calculator_check.png from results/summary_calculator.csv (v3 before and after the check)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "summary_calculator.csv"))) if r["model"] == "v3"]
labels = {"generated": "Generated\n(600)", "layouts": "New layouts\n(600)", "real-world": "Real-world\n(26)"}
panels = [("verdict_acc", "Verdict accuracy ↑"), ("value_acc", "Correct value given ↑"), ("false_alarm_rate", "False alarms ↓")]
C_V3, C_CHECK, INK, MUTED, GRID = "#2a65b8", "#cf6a17", "#1a1a1a", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
w = 0.36
for ax, (key, title) in zip(axes, panels):
    xs = range(len(rows))
    top = 100 if key != "false_alarm_rate" else 20
    for off, col, suffix in [(-w / 2 - 0.01, C_V3, "_before"), (w / 2 + 0.01, C_CHECK, "_after")]:
        vals = [float(r[key + suffix]) for r in rows]
        bars = ax.bar([x + off for x in xs], vals, w, color=col, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (1.5 if key != "false_alarm_rate" else 0.3), f"{v:.0f}", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(list(xs), [labels[r["test_set"]] for r in rows], fontsize=12, color=INK)
    top = 100 if key != "false_alarm_rate" else 20
    ax.set_ylim(0, top * 1.08)
    ax.set_yticks([top * i / 4 for i in range(5)], [f"{top * i / 4:.0f}%" for i in range(5)], color=MUTED)
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=15, color="#555555", pad=14)
fig.suptitle("v3 alone vs v3 + calculator check", x=0.01, ha="left", fontsize=19, fontweight="bold", color=INK)
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_V3), plt.Rectangle((0, 0), 1, 1, color=C_CHECK)],
           labels=["v3 model alone", "v3 + calculator check (re-runs the model's arithmetic)"],
           loc="upper left", bbox_to_anchor=(0.005, 0.945), ncol=2, frameon=False, fontsize=13)
fig.text(0.01, 0.01, "Same saved predictions, re-scored by scripts/rescore_calculator.py. No retraining; the check never sees the answer key.",
         fontsize=11, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 0.88))
fig.savefig(os.path.join(ROOT, "assets", "calculator_check.png"), dpi=130)
print("saved assets/calculator_check.png")
