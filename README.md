# Numeric Fact-Checker

A 4B-parameter model that **checks numeric claims against a source table**. It recomputes the
figure, says whether the claim is right, names the mistake if it is wrong, and gives the correct
value. Built end to end on [Adaption](https://adaptionlabs.ai/) for the *Adaptive Intelligence
Challenge* (December 2026).

- **Demo notebook (Kaggle):** [numeric-fact-checker-demo](https://www.kaggle.com/code/padminimatam/numeric-fact-checker-demo)
- **Visualize dashboard:** [checking-financial-math-answers.adaptionlabs.app](https://checking-financial-math-answers.adaptionlabs.app)
- **Model (Hugging Face):** [Padmini1/adaption_numeric_fact_checker_v2](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_v2)
- **Model (Kaggle):** https://www.kaggle.com/models/padminimatam/numeric-fact-checker-qwen3-4b
- **Base model:** Qwen3-4B-Base + LoRA adapter, trained with Adaption AutoScientist

![Results on 600 held-out claims](assets/results.png)

| Metric (600 held-out claims) | Qwen3-4B-Base, instructions + 3 examples | **Fine-tuned v2**, question only |
|---|---|---|
| Verdict accuracy | 71.5% | **85.8%** |
| Error-type accuracy | 32.8% | **55.6%** |
| Corrected-value accuracy | 48.7% | **65.3%** |
| False-alarm rate ↓ | 35.0% | **16.7%** |
| Miss rate ↓ | 24.2% | **12.5%** |

Verdicts: 112 fixed, 26 broken (exact McNemar p ≈ 6 × 10⁻¹⁴; 95% CI for the gain +10.7 to +18.0 points).

## The problem

Numbers in financial reports, invoices and AI-written summaries often look right and aren't: a
growth rate divided by the wrong base, a lakh figure reported as millions, a total taken from the
wrong row, two digits swapped. Small open models usually accept a confident-looking number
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
| 1. Pilot data | Adaption **Invent a Dataset** | 1,000 rows (100 credits). Audit: ~35–40% wrong labels, arithmetic or format; error types badly unbalanced. Not used for training. |
| 2. Verified data | `generator.py` + `verify.py` | Deterministic generator: every answer computed in code, exactly one injected error per wrong claim. Independent checker: 0 problems in 8,600 rows. |
| 3. Adaptation | Adaption **Improve Data Quality** + blueprint | Audited row by row: platform quality score fell 8.0 → 5.4, 1,308 verdicts flipped, error types replaced in 99% of rows. Training kept the original columns. |
| 4. Exploration | Adaption **Visualize** | Published dashboard of error-type balance, error type by document type, number formats and win rate ([see below](#exploring-the-data-with-visualize)). |
| 5. Training v1 | Adaption **AutoScientist** | Qwen3-4B-Base, LoRA. Better error types, but 73.8% false alarms. |
| 6. Diagnosis | `results/`, `reports/v1_results.md` | v1 wrote its verdict before doing the arithmetic; in 164 of 177 false alarms its own working agreed with the claim. |
| 7. Training v2 | Adaption **AutoScientist** | Working first, decision last; 8,000 rows. Final results above. |
| 8. Release | Hugging Face, Kaggle | Open LoRA weights, model card, this repo. |

Credits used: about 300 of 1,250 (training itself was free under an AutoScientist voucher).

## Exploring the data with Visualize

The Adaption **Visualize** dashboard is published at
[checking-financial-math-answers.adaptionlabs.app](https://checking-financial-math-answers.adaptionlabs.app).
It was built from the augmented training set (our 8,000 rows plus AutoScientist's general rows).

| Error-type balance | Error type by document type |
|---|---|
| ![Frequency of labeled error types](visualize_dashboard_1.png) | ![Error types by document type](visualize_dashboard_2.png) |

What it shows, and how to read it:

- **The six error types are balanced** (323–376 each in the 5,000 rows Visualize analysed; exactly 800 each
  in the full training set).
- **The mix of error types differs by document type.** This comes from the generator: some errors only fit
  some questions. A unit-scale error needs a unit-conversion question, so invoices (which have none) show
  0%; a percentage-base error needs a percentage question, so loans show 0%. Because document type
  partly predicts error type, a model could lean on that shortcut; the evaluation by error type
  (above) is the check against it.
- **Number formats** ([chart](visualize_dashboard_3.png)): Visualize reports 8.8% Indian-style
  numbers because it counts comma patterns (12,34,567 vs 1,234,567) across all numbers. Many Indian rows
  use small figures with no comma (e.g. "45.1 lakh"), so by rows the Indian share is 25.7%.

## Repository

```
generator.py          builds the dataset (deterministic, seeded)
verify.py             independent checks on any generated CSV
eval_core.py          parsing and scoring (verdict, error type, value, false alarms, misses)
evaluate.ipynb        Colab notebook: run a model on the test set and score it
numeric-fact-checker-demo.ipynb   Kaggle demo: load the model and check four example claims
scripts/
  reproduce_data.sh   rebuild data/train.csv and data/test.csv byte for byte, then verify
  rescore.py          re-score saved predictions + McNemar test and bootstrap CI
data/
  train.csv, train.jsonl   8,000 v2 training rows (jsonl is the file uploaded to Adaption)
  test.csv                 600 held-out test rows
  v1/                      the v1 data (old answer order), kept for the record
results/              metrics and predictions for every run (see below)
reports/
  adaptive_data_audit.md   row-by-row audit of the two Adaption data runs
  v1_results.md            v1 numbers, diagnosis, and what changed for v2
model_card/README.md  the Hugging Face model card
assets/               results chart and Visualize dashboard screenshots
```

### Runs in `results/`

| File stem | Model | Prompt | Max new tokens |
|---|---|---|---|
| `final_baseline_qwen3-4b` | Qwen3-4B-Base | instructions + 3 examples, reasoning-first | 400 |
| `final_v2_finetuned` | v2 adapter | question only | 400 |
| `v2_baseline_qwen3-4b_220tok`, `v2_finetuned_220tok` | as above | as above | 220 (some long answers cut off) |
| `v1_baseline_qwen3-4b` | Qwen3-4B-Base | instructions + 3 examples, verdict-first | 220 |
| `v1_finetuned` | v1 adapter | question only | 220 |

## Reproduce

```bash
pip install -r requirements.txt

# 1. rebuild the exact training and test data, and verify every row
bash scripts/reproduce_data.sh

# 2. re-score the saved predictions and test significance
python scripts/rescore.py results/predictions_final_baseline_qwen3-4b.csv results/predictions_final_v2_finetuned.csv
```

To re-run the models, open `evaluate.ipynb` in Google Colab (free T4 GPU) and follow the settings
in its first cell. Greedy decoding makes each run deterministic for a given library version.

## Dataset at a glance

- 8,000 training rows: 40% correct claims, 800 of each error type
- 7 document types: quarterly results, sales, budgets, invoices (GST/VAT/sales tax), loans and EMI, census/survey, lab measurements
- 7 question types: unit conversion, growth rate, percentage share, total, difference, average, ratio
- 25.7% Indian number formats (Rs, lakh, crore, 12,34,567 grouping); the rest USD/EUR
- No real companies or people; no data from any employer or client

## Limitations

Synthetic, templated data (seven document types); untested on real reports or long documents.
Small arithmetic slips are the weakest category. One error per claim. The model sometimes writes
stray tokens around its answer, so read the four fields with a regular expression (see
`eval_core.parse`). Use it to flag figures for a human, not to approve documents.

## License

Code and data: MIT. Model weights: Apache 2.0 (as the base model, Qwen3-4B-Base).
