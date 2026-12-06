# Adaptive Data audit

Two Adaption data runs were checked row by row before any training.

## 1. Invent a Dataset pilot (1,000 rows, 100 credits)
Platform quality: 7.4 (B), 15.3rd percentile.

| Problem | Rows |
|---|---|
| Marked INCORRECT although the correct value equals the claim | 104 |
| Explanation contradicts the INCORRECT verdict | 98 |
| Completion not in the 4-line format | 135 |
| Error-type mix (target ~100 each) | arithmetic 389, rounding 122, percentage_base 20, wrong_reference 17, unit_scale 7, digit_transposition 1 |

Hand check of 8 rows that passed the automatic checks: 2 still had wrong answers.
Estimated unusable rows: 35-40%.

**Decision:** build the training data with a deterministic generator (`generator.py`), where every
answer is computed in code and exactly one error of a known type is injected. `verify.py` checks all
5,000 training and 600 test rows independently: 0 problems.

## 2. Improve Data Quality on the verified dataset (5,000 rows, 50 credits)
Recipes: Prompt Rephrase + Prompt Metadata Injection + Prompt Deduplication + Checklist verification,
with a 7-rule blueprint forbidding changes to numbers, verdicts, error types and the 4-line format.

Platform quality: 8.0 (B, 31.5th percentile) before, 5.4 (C, 15.2nd percentile) after (-32.5%).

| Check on the adapted rows | Pass |
|---|---|
| All source numbers and the claimed answer kept in the prompt | 100% |
| Completion still in the 4-line format | 93.4% |
| CORRECT_VALUE unchanged | 73.2% |
| VERDICT unchanged | 72.8% (1,308 flipped, 1,089 of them correct claims relabelled INCORRECT) |
| ERROR_TYPE unchanged | **0.7%** (replaced by generic labels such as "Calculation Error") |
| Rows passing every check | **33 of 5,000** |

Other observations:
- Prompts grew from 79 to 192 words on average. The rewritten prompts spell out the method
  ("divide by 1,000", "round to two decimals"), which gives away the answer path, and they ask for a
  free-form output format that contradicts the 4-line completion.
- Several adapted completions contradict themselves (e.g. "VERDICT: Correct" with an explanation
  saying the claim is incorrect, or "1.4786% rounds to 1.4%").

**Decision:** train on the original verified version of the dataset. The adaptation run is kept as
evidence: the blueprint was not enforced on completions for this task, and exact numeric labels
need verification outside the platform.
