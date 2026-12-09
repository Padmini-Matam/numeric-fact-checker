# Calculator check: model + exact arithmetic

## The idea
The model shows its working before it decides, for example:

```
EXPLANATION: Recomputing, (812.9 - 728.6) / 812.9 x 100 = 10.4098%, which gives 10.4%. ...
```

Reading v3's predictions showed a clear pattern: the model usually **sets up** the calculation correctly
(right rows, right base, right formula) but sometimes **writes the wrong result**. Here the true value is
10.3703%. A 4B language model is good at the setup and unreliable at long multiplication and division.
A calculator is the opposite. So `calc_check.py` lets each do the part it is good at.

## What it does
`calc_check.verify(prompt, model_output)` runs after the model, on its text only:

1. **Arithmetic check.** It finds every `expression = result` step in EXPLANATION and re-runs it with exact
   arithmetic (`+ - × /`, percentages, `|abs|`, Indian and international digit grouping). If a step is
   wrong, it carries the corrected result into the later steps, rewrites CORRECT_VALUE, and decides the
   verdict again by comparing the claim with the corrected value at the same precision.
2. **Consistency check.** The verdict must agree with the model's own correct value. For example, a model
   that computes 1,02,098 and then says the claim "102198" matches is corrected to INCORRECT.
3. **Needs review.** If the final step changes units in a way the calculator cannot follow (such as lakh
   crore → rupees), the answer is flagged for a human, not changed.

It never uses the answer key: only the prompt (source, question, claim) and the model's output. When it
changes an answer, it adds a note to EXPLANATION saying which check corrected it. It cannot fix a wrong setup
(a wrong row, a wrong base, a misread unit); that remains the model's job.

Safety checks on the checker itself: on all 1,226 answer-key explanations (generated, layouts and real-world
sets), it flags **0** steps as wrong.

## Results
`python scripts/rescore_calculator.py` re-scores every saved run (no GPU) and writes
`results/summary_calculator.csv`. Verdicts fixed / broken are rows whose verdict went wrong → right and
right → wrong. p is an exact McNemar test on those changes.

| Model | Test set | Verdict | Error type | Correct value | False alarms ↓ | Misses ↓ | Fixed / broken | p |
|---|---|---|---|---|---|---|---|---|
| base (instructions + 3 examples) | generated (600) | 71.5 → 82.8 | 32.8 → 41.1 | 48.7 → 66.5 | 35.0 → 28.3 | 24.2 → 9.7 | 78 / 10 | 3 × 10⁻¹⁴ |
| v2 | generated | 85.8 → 93.0 | 55.6 → 60.8 | 65.3 → 83.8 | 16.7 → 7.9 | 12.5 → 6.4 | 49 / 6 | 2 × 10⁻⁹ |
| **v3** | generated | 87.0 → **93.0** | 74.7 → **78.3** | 70.0 → **86.7** | 14.6 → **6.2** | 11.9 → **7.5** | 41 / 5 | 4 × 10⁻⁸ |
| base | new layouts (600) | 80.0 → 85.8 | 36.9 → 43.3 | 57.2 → 69.2 | 22.9 → 23.3 | 17.8 → 7.8 | 50 / 15 | 2 × 10⁻⁵ |
| v2 | new layouts | 85.8 → 92.2 | 55.3 → 60.6 | 65.0 → 83.7 | 18.3 → 12.1 | 11.4 → 5.0 | 40 / 2 | 4 × 10⁻¹⁰ |
| **v3** | new layouts | 89.8 → **94.3** | 73.9 → **77.2** | 70.7 → **86.8** | 12.1 → **5.4** | 8.9 → **5.8** | 34 / 7 | 3 × 10⁻⁵ |
| base | real-world (26) | 80.8 → 100.0 | 42.9 → 64.3 | 73.1 → 100.0 | 8.3 → 0.0 | 28.6 → 0.0 | 5 / 0 | 0.06 |
| v2 | real-world | 88.5 → 96.2 | 57.1 → 64.3 | 65.4 → 84.6 | 16.7 → 8.3 | 7.1 → 0.0 | 2 / 0 | 0.5 |
| **v3** | real-world | 88.5 → **96.2** | 64.3 → **71.4** | 76.9 → **92.3** | 0.0 → **0.0** | 21.4 → **7.1** | 2 / 0 | 0.5 |

### Fine-tuning still matters
With the check applied to every model (exact McNemar, same rows):

- **v3 vs base:** verdict p ≈ 2 × 10⁻⁹ (generated) and 2 × 10⁻⁸ (layouts); error type p ≈ 8 × 10⁻²⁷ and 7 × 10⁻²⁴.
- **v3 vs v2:** verdict tied on generated (93.0 vs 93.0) and better on layouts (94.3 vs 92.2, p = 0.047); error
  type better on both (p ≈ 1 × 10⁻¹² and 1 × 10⁻⁹).
- **Real-world:** with the check, the base model also gets all 26 right and v3 gets 25. This set is too small
  to separate the models (no difference is significant); the 600-row sets are the reliable comparison.

The check fixes arithmetic. It does not teach the model which number to compute or how to name the mistake,
so the gap in error-type accuracy (78.3% for v3 against 41.1% for the base model) is the fine-tuning's work.

### Real-world claims the check changed (v3)
| Claim | Correct | v3 alone | v3 + check | Check |
|---|---|---|---|---|
| Nominal GDP growth "8.3%" | 9.1% (INCORRECT) | CORRECT | **INCORRECT, 9.1%** | arithmetic |
| Delhi GSDP rise "102198 crore" | 102098 crore (INCORRECT) | CORRECT | **INCORRECT** | consistency |
| RBI growth "16.3%" | 16.4% (INCORRECT) | value 16.3% | **value 16.4%** | arithmetic |
| Rupee change "34.1%" | 13.8% (INCORRECT) | value 13.9% | **value 13.8%** | arithmetic |
| Economic Survey change "45.1%" | 82.2% (INCORRECT) | value 82.0% | **value 82.2%** | arithmetic |

The one remaining miss, UPI value per transaction "₹383" (correct ₹3,830), is a multi-step unit conversion.
The check cannot follow it, so it marks the answer **needs review** instead of changing it. On the 600-row sets
the needs-review flag fires on 9 and 8 answers.

## Honest limits
- The rules were written while reading v3's predictions on the generated test set, and the consistency check
  was added after studying the Delhi miss. The v2 and base runs and the layouts set were not used to design
  it, and they show gains of the same size, so the check is not tuned to one run. A fresh test set would
  still be the cleanest confirmation.
- When the model copies an intermediate number wrongly (a line total in an invoice) and then makes a second
  mistake that happens to cancel it, the check can turn a right answer wrong. All 5 broken verdicts on the
  generated set are tax invoices of this kind.
- When the check changes a CORRECT verdict to INCORRECT, it names the error type from the numbers alone
  (unit scale, digit swap, rounding, otherwise arithmetic). It cannot detect a wrong base or a wrong row.
