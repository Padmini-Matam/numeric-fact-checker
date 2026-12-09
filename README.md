# Numeric Fact-Checker

A compact 4B-parameter model that **checks numeric claims against a source table**, small enough to run on
a single free GPU. It recomputes the
figure, says whether the claim is right, names the mistake if it is wrong, and gives the correct
value. Built end to end on [Adaption](https://adaptionlabs.ai/) for the *Adaptive Intelligence
Challenge* (December 2026).

- **Model (Hugging Face), v3:** [Padmini1/adaption_numeric_fact_checker_v3_augm](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_v3_augm)
- **Model (Kaggle):** https://www.kaggle.com/models/padminimatam/numeric-fact-checker-qwen3-4b
- **Demo notebook (Kaggle):** [numeric-fact-checker-demo](https://www.kaggle.com/code/padminimatam/numeric-fact-checker-demo)
- **Visualize dashboard:** [checking-financial-math-answers.adaptionlabs.app](https://checking-financial-math-answers.adaptionlabs.app)
- **Base model:** Qwen3-4B-Base + LoRA adapter, trained with Adaption AutoScientist

![Results on three test sets](assets/results.png)

| Test set | Metric | Qwen3-4B-Base, instructions + 3 examples | v2 | **v3**, question only |
|---|---|---|---|---|
| Generated (600) | Verdict accuracy | 71.5% | 85.8% | **87.0%** |
| | Error-type accuracy | 32.8% | 55.6% | **74.7%** |
| | False-alarm rate ↓ | 35.0% | 16.7% | **14.6%** |
| New layouts (600) | Verdict accuracy | 80.0% | 85.8% | **89.8%** |
| | Error-type accuracy | 36.9% | 55.3% | **73.9%** |
| | False-alarm rate ↓ | 22.9% | 18.3% | **12.1%** |
| Real-world (26) | Verdict accuracy | 80.8% | 88.5% | **88.5%** |
| | Error-type accuracy | 42.9% | 57.1% | **64.3%** |
| | False-alarm rate ↓ | 8.3% | 16.7% | **0.0%** |

v3 vs the base model on the generated set: verdict +15.5 points (exact McNemar p ≈ 9 × 10⁻¹⁵), error type
+41.9 points (p ≈ 2 × 10⁻³¹). Every number, with the misses and corrected-value accuracy, is in
[`results/summary_all.csv`](results/summary_all.csv) and the [model card](model_card/README.md).

### v3 + calculator check
The model sets up each calculation well but sometimes writes a wrong result. [`calc_check.py`](calc_check.py)
re-runs every step of the model's working with exact arithmetic, corrects the answer when a step slipped, and
checks that the verdict agrees with the model's own correct value. No retraining, no answer key.

![v3 alone vs v3 + calculator check](assets/calculator_check.png)

| Test set | v3 verdict | **v3 + check** | v3 correct value | **v3 + check** | v3 false alarms ↓ | **v3 + check** |
|---|---|---|---|---|---|---|
| Generated (600) | 87.0% | **93.0%** | 70.0% | **86.7%** | 14.6% | **6.2%** |
| New layouts (600) | 89.8% | **94.3%** | 70.7% | **86.8%** | 12.1% | **5.4%** |
| Real-world (26) | 88.5% | **96.2%** | 76.9% | **92.3%** | 0.0% | **0.0%** |

On the generated set the check fixed 41 verdicts and broke 5 (McNemar p ≈ 4 × 10⁻⁸). It helps every model, and
v3 + check still beats base + check by a wide margin on both 600-row sets (verdict p ≈ 2 × 10⁻⁹, error type
p ≈ 8 × 10⁻²⁷). Details and limits: [`reports/calculator_check.md`](reports/calculator_check.md).

## The problem

Numbers in financial reports, government statistics, invoices and AI-written summaries often look right
and aren't: a growth rate divided by the wrong base, a lakh figure reported as millions, a total taken
from the wrong row, two digits swapped. Small open models usually accept a confident-looking number
without recomputing it. This model is trained to recompute first and decide second.

**Input** (no system prompt):
```
SOURCE:
| Quarter | Revenue (Rs lakh) |
|---|---|
| Q2 FY26 | 80 |
| Q3 FY26 | 100 |

QUESTION: By what percentage did revenue change from Q2 FY26 to Q3 FY26, rounded to one decimal place?
CLAIMED ANSWER: 20.0%
```
**Output:**
```
EXPLANATION: Recomputing, (100 - 80) / 80 x 100 = 25%, which gives 25.0%. The claimed 20.0% does not match: it divides the change by the Q3 FY26 figure instead of the Q2 FY26 base.
CORRECT_VALUE: 25.0%
VERDICT: INCORRECT
ERROR_TYPE: percentage_base
```

Error types: `arithmetic`, `percentage_base`, `rounding`, `unit_scale`, `wrong_reference`,
`digit_transposition`, or `none` when the claim is correct.

## How it was built

| Step | Tool | What happened |
|---|---|---|
| 1. Pilot data | Adaption **Invent a Dataset** | 1,000 rows. Audit: ~35–40% wrong labels, arithmetic or format; error types badly unbalanced. Not used for training. |
| 2. Verified data | `generator.py` + `verify.py` | Deterministic generator: every answer computed in code, exactly one injected error per wrong claim. Independent checker: 0 problems. |
| 3. Adaptation | Adaption **Improve Data Quality** + blueprint | Audited row by row: platform quality score fell 8.0 → 5.4, 1,308 verdicts flipped, error types replaced in 99% of rows. Training kept the original columns. |
| 4. Exploration | Adaption **Visualize** | Published dashboard of error-type balance, error type by document type, number formats and win rate ([below](#exploring-the-data-with-visualize)). |
| 5. v1 | Adaption **AutoScientist** | Verdict written first: 73.8% false alarms. In 164 of 177 false alarms the model's own working agreed with the claim. |
| 6. v2 | Adaption **AutoScientist** | Working first, decision last; 8,000 rows. False alarms 16.7%. |
| 7. Real-world set | `realworld/` | 26 claims written by hand from CAG, RBI, PIB/MoSPI, Economic Survey, PRS and Delhi DES tables, checked by `build_realworld.py`. |
| 8. v3, first try | Adaption **AutoScientist** | Trained at the default learning rate (1e-5): format followed only 15% of the time. Caught by our own evaluation. |
| 9. v3 | Adaption **AutoScientist** | 12,000 rows with varied layouts and fairer arithmetic slips; LoRA r = 64, learning rate 2e-4, 5 epochs. Best on all three test sets. |
| 10. Calculator check | `calc_check.py` | Re-runs the model's own arithmetic and checks its verdict against its own correct value: v3 verdict accuracy 87.0% → 93.0% with no retraining. |
| 11. Release | Hugging Face, Kaggle | Open LoRA weights, model card, demo notebook, this repo. |

Credits used: about 480 of 1,250 (training itself was free under an AutoScientist voucher).
Reports: [`reports/adaptive_data_audit.md`](reports/adaptive_data_audit.md),
[`reports/v1_results.md`](reports/v1_results.md), [`reports/v3_results.md`](reports/v3_results.md),
[`reports/calculator_check.md`](reports/calculator_check.md).

## Exploring the data with Visualize

The Adaption **Visualize** dashboard is published at
[checking-financial-math-answers.adaptionlabs.app](https://checking-financial-math-answers.adaptionlabs.app).
It was built from the v2 augmented training set (our 8,000 rows plus AutoScientist's general rows).

| Error-type balance | Error type by document type |
|---|---|
| ![Frequency of labeled error types](assets/visualize_dashboard_1.png) | ![Error types by document type](assets/visualize_dashboard_2.png) |

- **The six error types are balanced** (323–376 each in the 5,000 rows Visualize analysed; exactly 800
  each in the full v2 training set).
- **The mix of error types differs by document type.** This comes from the generator: some errors only fit
  some questions. A unit-scale error needs a unit-conversion question, so invoices (which have none) show
  0%; a percentage-base error needs a percentage question, so loans show 0%. Because document type
  partly predicts error type, a model could lean on that shortcut; the per-error-type evaluation and the
  real-world set are the checks against it.
- **Number formats** ([chart](assets/visualize_dashboard_3.png)): Visualize reports 8.8% Indian-style
  numbers because it counts comma patterns (12,34,567 vs 1,234,567) across all numbers. Many Indian rows
  use small figures with no comma (e.g. "45.1 lakh"), so by rows the Indian share is about 26%.

## Repository

```
generator.py          builds the datasets (deterministic, seeded; --style v3 for varied layouts)
verify.py             independent checks on any generated CSV, in any table layout
eval_core.py          parsing and scoring (verdict, error type, value, false alarms, misses)
calc_check.py         calculator check: re-runs the model's arithmetic and corrects its answer
evaluate.ipynb        Colab notebook: run one model on one test set
kaggle/
  evaluate_all.ipynb          one unattended run: base, v2 and v3 on every test set
  evaluate_realworld.ipynb    the same, real-world set only
  numeric-fact-checker-demo.ipynb   demo: load v3 and check four example claims, with the calculator check
realworld/
  realworld_claims.txt  the 26 hand-written claims, with sources and working
  build_realworld.py    checks every claim and builds data/realworld_test.csv
scripts/
  reproduce_data.sh   rebuild every generated training and test file byte for byte, then verify
  rescore.py          re-score saved predictions + McNemar test and bootstrap CI
  rescore_calculator.py   apply the calculator check to every saved run (no GPU)
  make_calculator_chart.py  draw assets/calculator_check.png from its results
data/
  train_v3.csv, train_v3.jsonl   12,000 v3 training rows (jsonl is the file uploaded to Adaption)
  train.csv, train.jsonl         8,000 v2 training rows
  test.csv                       600 generated test claims
  test_layouts.csv               600 test claims in new layouts
  realworld_test.csv             26 real-world test claims
  v1/                            the v1 data (old answer order), kept for the record
results/              metrics and predictions for every run; summary_all.csv has the final table,
                      summary_calculator.csv the same runs with the calculator check
reports/              data audit, v1 diagnosis, v3 results, calculator check
model_card/README.md  the Hugging Face model card (v3)
assets/               results charts and Visualize dashboard screenshots
```

### Runs in `results/`

| Files | Model | Test set | Where |
|---|---|---|---|
| `predictions_final_baseline_qwen3-4b`, `predictions_final_v2_finetuned` | base, v2 | generated | Colab |
| `predictions_v3__test` | v3 | generated | Kaggle |
| `predictions_{base,v2,v3}__test_layouts` | all three | new layouts | Kaggle |
| `predictions_{base,v2,v3}__realworld_test` | all three | real-world | Kaggle |
| `v1_*`, `v2_*_220tok` | earlier runs | generated | Colab |

## Reproduce

```bash
pip install -r requirements.txt

# 1. rebuild the exact training and test data, and verify every row
bash scripts/reproduce_data.sh

# 2. re-score saved predictions and test significance (base vs v3, generated set)
python scripts/rescore.py results/predictions_final_baseline_qwen3-4b.csv results/predictions_v3__test.csv

# 3. apply the calculator check to every saved run
python scripts/rescore_calculator.py

# 4. check the real-world claims and rebuild their test file
python realworld/build_realworld.py realworld/realworld_claims.txt data/realworld_test.csv
```

To re-run the models, import `kaggle/evaluate_all.ipynb` into Kaggle (GPU T4 x2, Internet on) and use
Save & Run All. Greedy decoding makes each run deterministic for a given library version.

## Dataset at a glance (v3)

- 12,000 training rows: 40% correct claims, 1,200 of each error type
- 7 document types: quarterly results, sales, budgets, invoices (GST/VAT/sales tax), loans and EMI, census/survey, lab measurements
- Layouts: 64% markdown tables, 13% tab-separated, 13% space-aligned, 10% passages; transposed tables, shuffled rows and columns, units in notes, titles dropped
- 25.8% Indian number formats (Rs, lakh, crore, 12,34,567 grouping); the rest USD/EUR
- No real companies or people in training data; no data from any employer or client

## Limitations

Synthetic training data; the real-world set has only 26 claims. Arithmetic is the model's weakest skill, so
use it with `calc_check.py`, which fixes most slips and also catches verdicts that contradict the model's own
value (1,02,098 vs 102198). Neither fixes a wrong setup, and multi-step unit conversions (lakh crore → rupees)
can still fail: the check marks those "needs review". One error per claim. The
model sometimes writes stray tokens around its answer, so read the four fields with a regular expression
(see `eval_core.parse`). Use it to flag figures for a human, not to approve documents.

## License

Code and data: MIT. Model weights: Apache 2.0 (as the base model, Qwen3-4B-Base).
