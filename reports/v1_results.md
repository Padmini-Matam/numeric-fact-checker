# v1 results and what changed for v2

Test set: 600 held-out rows (same questions for every run), scored by `eval_core.py`.

| Metric | Qwen3-4B-Base (instructions + 3 examples) | v1 fine-tuned (prompt only) |
|---|---|---|
| Format followed | 100.0 | 100.0 |
| Verdict accuracy | 55.5 | 61.7 |
| Error-type accuracy (on incorrect claims) | 19.7 | 46.4 |
| Corrected-value accuracy | 35.7 | 33.3 |
| False-alarm rate (lower is better) | 58.8 | 73.8 |
| Miss rate (lower is better) | 35.0 | 14.7 |

v1 per error type (error-type accuracy): unit_scale 98.3, percentage_base 86.7, rounding 60.0,
digit_transposition 18.3, arithmetic 10.0, wrong_reference 5.0.

## Diagnosis
v1 completions put `VERDICT` on the first line, so the model had to commit to a verdict before doing
any arithmetic. In 164 of its 177 false alarms, the model's own recomputation agreed with the claim,
yet the verdict line (already written) said INCORRECT.

## v2 change
Completion order is now reasoning first, decision last:

```
EXPLANATION: <recomputation, then whether the claim matches>
CORRECT_VALUE: ...
VERDICT: ...
ERROR_TYPE: ...
```

Training rows: 8,000 (seed 11), same generator and balance (40% correct, 800 per error type),
0 overlap with the test set. Test prompts are unchanged; test completions were reordered only.
The baseline is re-run with the new order in its instructions and examples so the comparison stays fair.
