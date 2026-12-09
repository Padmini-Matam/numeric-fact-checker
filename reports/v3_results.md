# v3: what changed and what it achieved

## What changed from v2
- **Data:** `generator.py --style v3`, 12,000 rows (v2: 8,000). Same six error types and 40% correct claims.
  - Varied layouts: tab-separated and space-aligned tables, transposed tables, passages, shuffled rows and
    columns, units moved to a note, titles dropped, tables of 2 to 7 rows.
  - Fairer arithmetic slips: large, small (at least 3 units of the last digit) and single-digit changes, so
    an arithmetic error cannot be mistaken for a rounding error.
- **Training:** AutoScientist chose LoRA r = 64 / alpha = 128, learning rate 2e-4, 5 epochs, batch 8
  (v2: r = 32, 6e-5, 4 epochs). So v3 differs from v2 in data and settings.

## A failed first attempt
The first v3 run (`Padmini1/adaption_numeric_fact_checker_v3`) trained at the default learning rate of
1e-5 for 3 epochs; an edit to the config did not take effect. On the generated test set it followed the
output format only 15.2% of the time (verdict accuracy 13.0%). Lesson: check the configuration a model was
actually trained with, and evaluate every model yourself.

## Results
See `results/summary_all.csv` for every number. v3 against the same base model (instructions + 3 examples):

| Test set | Verdict | Error type | Corrected value | False alarms | Misses |
|---|---|---|---|---|---|
| Generated (600) | 71.5 → **87.0** | 32.8 → **74.7** | 48.7 → **70.0** | 35.0 → **14.6** | 24.2 → **11.9** |
| New layouts (600) | 80.0 → **89.8** | 36.9 → **73.9** | 57.2 → **70.7** | 22.9 → **12.1** | 17.8 → **8.9** |
| Real-world (26) | 80.8 → **88.5** | 42.9 → **64.3** | 73.1 → **76.9** | 8.3 → **0.0** | 28.6 → **21.4** |

v3 against v2 (exact McNemar, same rows): verdict +1.2 (p = 0.44) on generated and +4.0 (p = 0.003) on
new layouts; error type +19.1 and +18.6 (both p < 10⁻¹⁰); corrected value +4.7 (p = 0.002) and +5.7 (p ≈ 2 × 10⁻⁴).

## Real-world claims v3 got wrong (3 of 26)
| Claim | Correct | v3 said | Why |
|---|---|---|---|
| Delhi GSDP rise "102198 crore" | 102098 crore | CORRECT (computed 1,02,098) | computed the right value but did not compare it with an ungrouped number |
| UPI value per transaction "₹383" | ₹3,830 | CORRECT | multi-step conversion lakh crore → crore → rupees |
| Nominal GDP growth "8.3%" | 9.1% | CORRECT (computed 8.34%) | its own arithmetic slipped and matched the wrong claim |

The calculator check (`calc_check.py`, `reports/calculator_check.md`) fixes the Delhi and GDP cases and marks
the UPI case "needs review": v3 + check gets 25 of 26 real-world claims right.

## Environments
Base and v2 on the generated test set come from the Colab runs (`results/predictions_final_*.csv`); all other
runs come from one Kaggle notebook (`kaggle/evaluate_all.ipynb`). Re-running base and v2 on Kaggle gave
70.8% and 85.7% verdict accuracy, against 71.5% and 85.8% on Colab.
